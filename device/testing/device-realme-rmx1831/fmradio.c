// SPDX-License-Identifier: MIT
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#define FM_IOC_MAGIC   0xf5
#define FM_BAND_UE     1
#define FM_SPACE_50K   5
#define FM_FREQ_MIN    8750
#define FM_FREQ_MAX    10800
#define FM_FREQ_STEP   10

struct fm_tune_parm {
	uint8_t err;
	uint8_t band;
	uint8_t space;
	uint8_t hilo;
	uint8_t deemphasis;
	uint16_t freq;
};

struct fm_softmute_tune_t {
	int32_t rssi;
	uint16_t freq;
	int32_t valid;
};

#define FM_IOCTL_POWERUP        _IOWR(FM_IOC_MAGIC, 0, struct fm_tune_parm *)
#define FM_IOCTL_POWERDOWN      _IOWR(FM_IOC_MAGIC, 1, int32_t *)
#define FM_IOCTL_TUNE           _IOWR(FM_IOC_MAGIC, 2, struct fm_tune_parm *)
#define FM_IOCTL_SETVOL         _IOWR(FM_IOC_MAGIC, 4, uint32_t *)
#define FM_IOCTL_MUTE           _IOWR(FM_IOC_MAGIC, 6, uint32_t *)
#define FM_IOCTL_GETRSSI        _IOWR(FM_IOC_MAGIC, 7, int32_t *)
#define FM_IOCTL_GETCHIPID      _IOWR(FM_IOC_MAGIC, 10, uint16_t *)
#define FM_IOCTL_ANA_SWITCH     _IOWR(FM_IOC_MAGIC, 30, int32_t *)
#define FM_IOCTL_SETMONOSTERO   _IOWR(FM_IOC_MAGIC, 37, int32_t)
#define FM_IOCTL_PRE_SEARCH     _IOWR(FM_IOC_MAGIC, 45, int32_t)
#define FM_IOCTL_RESTORE_SEARCH _IOWR(FM_IOC_MAGIC, 46, int32_t)
#define FM_IOCTL_SOFT_MUTE_TUNE _IOWR(FM_IOC_MAGIC, 63, struct fm_softmute_tune_t *)

struct biquad_coeff {
	double b0, b1, b2, a1, a2;
};

struct biquad_state {
	double z1, z2;
};

/* 4th-order Butterworth LPF coefficients for Fs = 48000 Hz */
static const struct biquad_coeff LPF_9000[2] = {
	{ 0.228035544045, 0.456071088089, 0.228035544045, -0.565450073894, 0.477592250073 },
	{ 0.166522467270, 0.333044934539, 0.166522467270, -0.412918704481, 0.079008573559 },
};

static const struct biquad_coeff LPF_6000[2] = {
	{ 0.115258015230, 0.230516030460, 0.115258015230, -1.113029854163, 0.574061915084 },
	{ 0.088579356245, 0.177158712491, 0.088579356245, -0.855397932775, 0.209715357757 },
};

static volatile sig_atomic_t running = 1;
static pid_t arecord_pid = -1;
static pid_t dsp_pid = -1;
static pid_t paplay_pid = -1;
static int nr_ctrl_wr = -1;
static char card_id[16] = "1";
static int audio_active;

static void on_sig(int sig)
{
	(void)sig;
	running = 0;
}

static uint16_t parse_mhz(const char *s)
{
	double mhz = strtod(s, NULL);
	long k10 = (long)(mhz * 100.0 + 0.5);

	if (k10 < FM_FREQ_MIN)
		k10 = FM_FREQ_MIN;
	if (k10 > FM_FREQ_MAX)
		k10 = FM_FREQ_MAX;
	return (uint16_t)k10;
}

static void find_sound_card(void)
{
	FILE *f = fopen("/proc/asound/cards", "r");
	char line[256];
	int idx;

	if (!f)
		return;
	while (fgets(line, sizeof(line), f)) {
		if (strstr(line, "mt6771") && sscanf(line, " %d", &idx) == 1) {
			snprintf(card_id, sizeof(card_id), "%d", idx);
			break;
		}
	}
	fclose(f);
}

static void run_amixer(const char *ctrl, const char *val)
{
	pid_t pid = fork();

	if (pid == 0) {
		int devnull = open("/dev/null", O_WRONLY);
		if (devnull >= 0) {
			dup2(devnull, STDOUT_FILENO);
			dup2(devnull, STDERR_FILENO);
			close(devnull);
		}
		execlp("amixer", "amixer", "-q", "-c", card_id, "cset",
		       ctrl, val, (char *)NULL);
		_exit(127);
	}
	if (pid > 0)
		waitpid(pid, NULL, 0);
}

static void setup_fm_mixer(void)
{
	run_amixer("name='PGA L Mux'", "None");
	run_amixer("name='PGA R Mux'", "None");
	run_amixer("name='UL2_CH1 ADDA_UL_CH1'", "1");
	run_amixer("name='UL2_CH2 ADDA_UL_CH2'", "1");
	run_amixer("name='UL2_CH1 CONNSYS_I2S_CH1'", "1");
	run_amixer("name='UL2_CH2 CONNSYS_I2S_CH2'", "1");
}

static void teardown_fm_mixer(void)
{
	run_amixer("name='UL2_CH1 CONNSYS_I2S_CH1'", "0");
	run_amixer("name='UL2_CH2 CONNSYS_I2S_CH2'", "0");
	run_amixer("name='UL2_CH1 ADDA_UL_CH1'", "0");
	run_amixer("name='UL2_CH2 ADDA_UL_CH2'", "0");
}

static inline double biquad_step(const struct biquad_coeff *c,
				  struct biquad_state *s, double x)
{
	double y = c->b0 * x + s->z1;

	s->z1 = c->b1 * x - c->a1 * y + s->z2;
	s->z2 = c->b2 * x - c->a2 * y;
	return y;
}

static int read_full_frames(int fd, int16_t *buf, size_t max_bytes)
{
	size_t got = 0;

	/* Align to 4-byte stereo S16_LE frame boundary */
	while (got == 0 || (got % 4) != 0) {
		ssize_t r = read(fd, (char *)buf + got, max_bytes - got);
		if (r == 0)
			return (int)got;
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		got += (size_t)r;
		if (got >= max_bytes)
			break;
	}
	return (int)got;
}

static int write_all(int fd, const void *buf, size_t len)
{
	size_t off = 0;

	while (off < len) {
		ssize_t w = write(fd, (const char *)buf + off, len - off);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		off += (size_t)w;
	}
	return 0;
}

static void dsp_worker(int in_fd, int out_fd, int ctrl_fd, int nr_mode)
{
	int16_t buf[512]; /* 256 stereo frames = 1024 bytes (~5.3 ms @ 48 kHz) */
	struct biquad_state st[2][2];
	double gate_env = 0.0;
	double gate_gain = 1.0;
	char c;

	memset(st, 0, sizeof(st));
	fcntl(ctrl_fd, F_SETFL, O_NONBLOCK);

	for (;;) {
		int nbytes = read_full_frames(in_fd, buf, sizeof(buf));
		if (nbytes <= 0)
			break;

		while (read(ctrl_fd, &c, 1) == 1) {
			if (c >= '0' && c <= '2') {
				int next = c - '0';
				if (next != nr_mode) {
					nr_mode = next;
					memset(st, 0, sizeof(st));
					gate_gain = 1.0;
				}
			}
		}

		if (nr_mode > 0) {
			const struct biquad_coeff *lpf =
				(nr_mode >= 2) ? LPF_6000 : LPF_9000;
			int frames = nbytes / 4;
			double block_abs = 0.0;
			double l_tmp[256], r_tmp[256];

			for (int i = 0; i < frames; i++) {
				double xl = (double)buf[i * 2];
				double xr = (double)buf[i * 2 + 1];

				xl = biquad_step(&lpf[0], &st[0][0], xl);
				xl = biquad_step(&lpf[1], &st[0][1], xl);
				xr = biquad_step(&lpf[0], &st[1][0], xr);
				xr = biquad_step(&lpf[1], &st[1][1], xr);
				l_tmp[i] = xl;
				r_tmp[i] = xr;

				double ax = xl >= 0.0 ? xl : -xl;
				double ay = xr >= 0.0 ? xr : -xr;
				if (ax > block_abs)
					block_abs = ax;
				if (ay > block_abs)
					block_abs = ay;
			}

			if (nr_mode >= 2) {
				/* Smooth adaptive floor attenuation on quiet pauses */
				double alpha = (block_abs > gate_env) ? 0.35 : 0.05;
				gate_env += alpha * (block_abs - gate_env);
				double target = (gate_env < 750.0) ? 0.25 : 1.0;
				double galpha = (target > gate_gain) ? 0.30 : 0.06;
				gate_gain += galpha * (target - gate_gain);
			} else {
				gate_gain = 1.0;
			}

			for (int i = 0; i < frames; i++) {
				long yl = (long)(l_tmp[i] * gate_gain);
				long yr = (long)(r_tmp[i] * gate_gain);

				if (yl > 32767)
					yl = 32767;
				else if (yl < -32768)
					yl = -32768;
				if (yr > 32767)
					yr = 32767;
				else if (yr < -32768)
					yr = -32768;
				buf[i * 2] = (int16_t)yl;
				buf[i * 2 + 1] = (int16_t)yr;
			}
		}

		if (write_all(out_fd, buf, (size_t)nbytes) < 0)
			break;
	}
}

static void stop_audio_pipe(void)
{
	if (!audio_active)
		return;
	if (nr_ctrl_wr >= 0) {
		close(nr_ctrl_wr);
		nr_ctrl_wr = -1;
	}
	if (arecord_pid > 0) {
		kill(arecord_pid, SIGTERM);
		waitpid(arecord_pid, NULL, 0);
		arecord_pid = -1;
	}
	if (dsp_pid > 0) {
		kill(dsp_pid, SIGTERM);
		waitpid(dsp_pid, NULL, 0);
		dsp_pid = -1;
	}
	if (paplay_pid > 0) {
		kill(paplay_pid, SIGTERM);
		waitpid(paplay_pid, NULL, 0);
		paplay_pid = -1;
	}
	teardown_fm_mixer();
	audio_active = 0;
}

static int start_audio_pipe(int nr_mode)
{
	int p_cap[2], p_play[2], p_ctrl[2];
	char pcm_dev[32];

	setup_fm_mixer();
	if (pipe(p_cap) < 0 || pipe(p_play) < 0 || pipe(p_ctrl) < 0) {
		perror("pipe");
		teardown_fm_mixer();
		return -1;
	}

	snprintf(pcm_dev, sizeof(pcm_dev), "hw:%s,4", card_id);

	arecord_pid = fork();
	if (arecord_pid == 0) {
		int devnull = open("/dev/null", O_WRONLY);
		if (devnull >= 0) {
			dup2(devnull, STDERR_FILENO);
			close(devnull);
		}
		close(p_cap[0]);
		close(p_play[0]);
		close(p_play[1]);
		close(p_ctrl[0]);
		close(p_ctrl[1]);
		dup2(p_cap[1], STDOUT_FILENO);
		close(p_cap[1]);
		execlp("arecord", "arecord", "-D", pcm_dev,
		       "-f", "S16_LE", "-r", "48000", "-c", "2",
		       "-t", "raw", "-q", (char *)NULL);
		_exit(127);
	}

	dsp_pid = fork();
	if (dsp_pid == 0) {
		signal(SIGPIPE, SIG_IGN);
		close(p_cap[1]);
		close(p_play[0]);
		close(p_ctrl[1]);
		dsp_worker(p_cap[0], p_play[1], p_ctrl[0], nr_mode);
		_exit(0);
	}

	paplay_pid = fork();
	if (paplay_pid == 0) {
		int devnull = open("/dev/null", O_WRONLY);
		const char *suid = getenv("SUDO_UID");
		if (devnull >= 0) {
			dup2(devnull, STDOUT_FILENO);
			dup2(devnull, STDERR_FILENO);
			close(devnull);
		}
		if (!getenv("XDG_RUNTIME_DIR") && suid && *suid) {
			char rdir[64];
			snprintf(rdir, sizeof(rdir), "/run/user/%s", suid);
			setenv("XDG_RUNTIME_DIR", rdir, 0);
		}
		close(p_cap[0]);
		close(p_cap[1]);
		close(p_ctrl[0]);
		close(p_ctrl[1]);
		close(p_play[1]);
		dup2(p_play[0], STDIN_FILENO);
		close(p_play[0]);
		execlp("paplay", "paplay", "--raw", "--rate=48000",
		       "--channels=2", "--format=s16le",
		       "--latency-msec=40", "--stream-name=FM Radio",
		       (char *)NULL);
		_exit(127);
	}

	close(p_cap[0]);
	close(p_cap[1]);
	close(p_play[0]);
	close(p_play[1]);
	close(p_ctrl[0]);
	nr_ctrl_wr = p_ctrl[1];

	if (arecord_pid < 0 || dsp_pid < 0 || paplay_pid < 0) {
		audio_active = 1;
		stop_audio_pipe();
		return -1;
	}

	audio_active = 1;
	return 0;
}

static void apply_nr_mode(int fd, int nr_mode)
{
	int32_t mono = (nr_mode > 0) ? 1 : 0;

	ioctl(fd, FM_IOCTL_SETMONOSTERO, &mono);
	if (nr_ctrl_wr >= 0) {
		char c = (char)('0' + nr_mode);
		if (write(nr_ctrl_wr, &c, 1) < 0)
			(void)0;
	}
}

static void fm_softmute_seek(int fd, struct fm_tune_parm *tp, int dir)
{
	const int total = (FM_FREQ_MAX - FM_FREQ_MIN) / FM_FREQ_STEP + 1;
	uint16_t cur = tp->freq;
	uint16_t best_freq = cur;
	int32_t best_rssi = -10000;
	int found_valid = 0;

	ioctl(fd, FM_IOCTL_PRE_SEARCH, 0);

	for (int i = 0; i < total && running; i++) {
		struct fm_softmute_tune_t sm;
		long next = (long)cur + (long)dir * FM_FREQ_STEP;

		if (next > FM_FREQ_MAX)
			next = FM_FREQ_MIN;
		else if (next < FM_FREQ_MIN)
			next = FM_FREQ_MAX;
		cur = (uint16_t)next;

		memset(&sm, 0, sizeof(sm));
		sm.freq = cur;
		if (ioctl(fd, FM_IOCTL_SOFT_MUTE_TUNE, &sm) < 0)
			continue;

		if (sm.rssi > best_rssi) {
			best_rssi = sm.rssi;
			best_freq = cur;
		}
		if (sm.valid) {
			best_freq = cur;
			best_rssi = sm.rssi;
			found_valid = 1;
			break;
		}
	}

	ioctl(fd, FM_IOCTL_RESTORE_SEARCH, 0);

	tp->freq = best_freq;
	if (ioctl(fd, FM_IOCTL_TUNE, tp) < 0)
		perror("FM_IOCTL_TUNE");
	else
		printf("Seek %.2f MHz (rssi=%d, %s)\n", tp->freq / 100.0,
		       best_rssi, found_valid ? "valid" : "strongest peak");
}

struct peak_entry {
	uint16_t freq;
	int32_t rssi;
};

static void fm_band_scan(int fd, struct fm_tune_parm *tp, int restore_freq)
{
	uint16_t saved = tp->freq;
	struct peak_entry peaks[5];
	int valid_cnt = 0;

	for (int i = 0; i < 5; i++) {
		peaks[i].freq = 0;
		peaks[i].rssi = -10000;
	}

	printf("Scanning 87.5 - 108.0 MHz...\n");
	fflush(stdout);
	ioctl(fd, FM_IOCTL_PRE_SEARCH, 0);

	for (uint16_t f = FM_FREQ_MIN; f <= FM_FREQ_MAX && running; f += FM_FREQ_STEP) {
		struct fm_softmute_tune_t sm;

		memset(&sm, 0, sizeof(sm));
		sm.freq = f;
		if (ioctl(fd, FM_IOCTL_SOFT_MUTE_TUNE, &sm) < 0)
			continue;

		if (sm.valid) {
			printf("  %.1f MHz (rssi=%d, valid)\n", f / 100.0, sm.rssi);
			valid_cnt++;
		}
		for (int i = 0; i < 5; i++) {
			if (sm.rssi > peaks[i].rssi) {
				for (int j = 4; j > i; j--)
					peaks[j] = peaks[j - 1];
				peaks[i].freq = f;
				peaks[i].rssi = sm.rssi;
				break;
			}
		}
	}

	ioctl(fd, FM_IOCTL_RESTORE_SEARCH, 0);

	if (valid_cnt == 0) {
		printf("No channel exceeded soft-mute threshold; top peaks:\n");
		for (int i = 0; i < 5 && peaks[i].freq; i++)
			printf("  %.1f MHz (rssi=%d)\n",
			       peaks[i].freq / 100.0, peaks[i].rssi);
	}

	if (restore_freq) {
		tp->freq = saved;
		ioctl(fd, FM_IOCTL_TUNE, tp);
	}
}

static void print_usage(void)
{
	printf("Usage: fmradio [--no-audio] [--short-ant] [--nr 0|1|2] [freq_mhz | scan]\n"
	       "  --nr 0|1|2  Noise reduction: 0=off(stereo), 1=low(mono+9kHz), 2=high(mono+6kHz+gate)\n"
	       "Interactive commands:\n"
	       "  t <MHz>  Tune frequency\n"
	       "  u / d    Seek up / down (SOFT_MUTE_TUNE)\n"
	       "  s        Scan 87.5 - 108.0 MHz\n"
	       "  f <0-2>  Set noise reduction level (0=off, 1=low, 2=high)\n"
	       "  a <0|1>  Antenna: 0=headphone (default), 1=internal\n"
	       "  r        Read RSSI\n"
	       "  m / n    Mute / Unmute\n"
	       "  v <0-15> Set volume\n"
	       "  q        Quit\n");
}

int main(int argc, char **argv)
{
	struct fm_tune_parm tp = {
		.band = FM_BAND_UE,
		.space = FM_SPACE_50K,
		.freq = 9830,
	};
	struct sigaction sa;
	int fd, ret, pd = 0;
	int play_audio = 1;
	int do_scan = 0;
	int nr_mode = 1;
	int32_t ant = 0;
	uint16_t chip = 0;
	uint32_t vol = 15, mute = 0;
	int32_t rssi = 0;
	char line[64];

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
			print_usage();
			return 0;
		} else if (!strcmp(argv[i], "--no-audio")) {
			play_audio = 0;
		} else if (!strcmp(argv[i], "--short-ant")) {
			ant = 1;
		} else if (!strcmp(argv[i], "--nr") && i + 1 < argc) {
			nr_mode = atoi(argv[++i]);
			if (nr_mode < 0)
				nr_mode = 0;
			if (nr_mode > 2)
				nr_mode = 2;
		} else if (!strcmp(argv[i], "scan")) {
			do_scan = 1;
			play_audio = 0;
		} else {
			tp.freq = parse_mhz(argv[i]);
		}
	}

	find_sound_card();

	fd = open("/dev/fm", O_RDWR);
	if (fd < 0) {
		perror("open /dev/fm");
		return 1;
	}

	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = on_sig;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);

	ret = ioctl(fd, FM_IOCTL_POWERUP, &tp);
	if (ret < 0) {
		perror("FM_IOCTL_POWERUP");
		close(fd);
		return 1;
	}

	ioctl(fd, FM_IOCTL_GETCHIPID, &chip);
	ioctl(fd, FM_IOCTL_ANA_SWITCH, &ant);
	ioctl(fd, FM_IOCTL_SETVOL, &vol);
	ioctl(fd, FM_IOCTL_MUTE, &mute);

	if (do_scan) {
		fm_band_scan(fd, &tp, 0);
		ioctl(fd, FM_IOCTL_POWERDOWN, &pd);
		close(fd);
		return 0;
	}

	if (play_audio && start_audio_pipe(nr_mode) < 0)
		fprintf(stderr, "Warning: failed to start CONNSYS_I2S audio pipe\n");
	apply_nr_mode(fd, nr_mode);

	ioctl(fd, FM_IOCTL_GETRSSI, &rssi);
	printf("FM on (chip=0x%04x freq=%.2f MHz rssi=%d ant=%d nr=%d audio=%s)\n",
	       chip, tp.freq / 100.0, rssi, ant, nr_mode,
	       audio_active ? "on" : "off");
	fflush(stdout);

	while (running) {
		if (!fgets(line, sizeof(line), stdin)) {
			while (running)
				pause();
			break;
		}
		if (line[0] == 'q')
			break;
		if (line[0] == 't') {
			tp.freq = parse_mhz(line + 1);
			if (ioctl(fd, FM_IOCTL_TUNE, &tp) < 0)
				perror("FM_IOCTL_TUNE");
			else
				printf("Tuned %.2f MHz\n", tp.freq / 100.0);
		} else if (line[0] == 'u' || line[0] == 'd') {
			fm_softmute_seek(fd, &tp, (line[0] == 'd') ? -1 : 1);
		} else if (line[0] == 's') {
			fm_band_scan(fd, &tp, 1);
		} else if (line[0] == 'f') {
			nr_mode = atoi(line + 1);
			if (nr_mode < 0)
				nr_mode = 0;
			if (nr_mode > 2)
				nr_mode = 2;
			apply_nr_mode(fd, nr_mode);
			printf("NR=%d\n", nr_mode);
		} else if (line[0] == 'a') {
			ant = (atoi(line + 1) != 0) ? 1 : 0;
			if (ioctl(fd, FM_IOCTL_ANA_SWITCH, &ant) < 0)
				perror("FM_IOCTL_ANA_SWITCH");
			else
				printf("Antenna=%d\n", ant);
		} else if (line[0] == 'r') {
			if (ioctl(fd, FM_IOCTL_GETRSSI, &rssi) < 0)
				perror("FM_IOCTL_GETRSSI");
			else
				printf("RSSI=%d\n", rssi);
		} else if (line[0] == 'm' || line[0] == 'n') {
			mute = (line[0] == 'm') ? 1 : 0;
			ioctl(fd, FM_IOCTL_MUTE, &mute);
			printf("Mute=%u\n", mute);
		} else if (line[0] == 'v') {
			vol = (uint32_t)strtoul(line + 1, NULL, 10);
			if (vol > 15)
				vol = 15;
			ioctl(fd, FM_IOCTL_SETVOL, &vol);
			printf("Vol=%u\n", vol);
		}
		fflush(stdout);
	}

	stop_audio_pipe();
	ioctl(fd, FM_IOCTL_POWERDOWN, &pd);
	close(fd);
	return 0;
}
