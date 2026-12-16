/* SPDX-License-Identifier: GPL-2.0 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#define WMT_DETECT_IOC_MAGIC        'w'
#define COMBO_IOCTL_GET_SOC_CHIP_ID _IOR(WMT_DETECT_IOC_MAGIC, 3, int)
#define COMBO_IOCTL_SET_CHIP_ID     _IOW(WMT_DETECT_IOC_MAGIC, 1, int)
#define COMBO_IOCTL_DO_MODULE_INIT  _IOR(WMT_DETECT_IOC_MAGIC, 4, int)

#define WMT_IOC_MAGIC               0xa0
#define WMT_IOCTL_SET_PATCH_NAME    _IOW(WMT_IOC_MAGIC, 4, char *)
#define WMT_IOCTL_SET_STP_MODE      _IOW(WMT_IOC_MAGIC, 5, int)
#define WMT_IOCTL_GET_CHIP_INFO     _IOR(WMT_IOC_MAGIC, 12, int)
#define WMT_IOCTL_SET_PATCH_NUM     _IOW(WMT_IOC_MAGIC, 14, int)
#define WMT_IOCTL_SET_PATCH_INFO    _IOW(WMT_IOC_MAGIC, 15, char *)
#define WMT_IOCTL_WMT_CFG_NAME      _IOWR(WMT_IOC_MAGIC, 21, char *)

#define STP_BTIF_FULL               0x03
#define WMT_FM_COMM                 2
#define MTK_STP_MODE_BTIF           ((WMT_FM_COMM << 4) | STP_BTIF_FULL)

#define FW_DIR                      "/lib/firmware"
#define ROM_PATCH_PREFIX            "ROMv4_be_patch_"

struct wmt_patch_info {
	uint32_t dowloadSeq;
	uint8_t addRess[4];
	uint8_t patchName[256];
};

static int wait_for_node(const char *path, int timeout_ms)
{
	int elapsed = 0;

	while (elapsed < timeout_ms) {
		if (access(path, F_OK) == 0)
			return 0;
		usleep(50 * 1000);
		elapsed += 50;
	}
	return -1;
}

static int parse_rom_patches(struct wmt_patch_info *patches, int max_patches, int *out_num)
{
	DIR *dir;
	struct dirent *de;
	int found = 0;
	int total_num = 0;

	dir = opendir(FW_DIR);
	if (!dir) {
		perror("opendir " FW_DIR);
		return -1;
	}

	while ((de = readdir(dir)) != NULL && found < max_patches) {
		char fullpath[512];
		uint8_t hdr[28];
		FILE *fp;
		uint8_t b24;
		int seq, num;

		if (strncmp(de->d_name, ROM_PATCH_PREFIX, strlen(ROM_PATCH_PREFIX)) != 0)
			continue;

		snprintf(fullpath, sizeof(fullpath), "%s/%s", FW_DIR, de->d_name);
		fp = fopen(fullpath, "rb");
		if (!fp) {
			perror(fullpath);
			continue;
		}
		if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
			fclose(fp);
			continue;
		}
		fclose(fp);

		b24 = hdr[24];
		num = (b24 >> 4) & 0xf;
		seq = b24 & 0xf;
		if (num == 0 || seq == 0 || seq > max_patches)
			continue;

		memset(&patches[found], 0, sizeof(patches[found]));
		patches[found].dowloadSeq = (uint32_t)seq;
		patches[found].addRess[0] = 0x00;
		patches[found].addRess[1] = hdr[25];
		patches[found].addRess[2] = hdr[26];
		patches[found].addRess[3] = hdr[27];
		snprintf((char *)patches[found].patchName,
			 sizeof(patches[found].patchName), "%s", de->d_name);

		printf("[wmt_loader] patch[%d]: seq=%d/%d addr=%02x:%02x:%02x:%02x file=%s\n",
		       found, seq, num,
		       patches[found].addRess[0], patches[found].addRess[1],
		       patches[found].addRess[2], patches[found].addRess[3],
		       patches[found].patchName);

		if (num > total_num)
			total_num = num;
		found++;
	}
	closedir(dir);

	if (found == 0 || total_num == 0) {
		fprintf(stderr, "[wmt_loader] no valid " ROM_PATCH_PREFIX " files in " FW_DIR "\n");
		return -1;
	}
	*out_num = total_num;
	return found;
}

static int detect_and_init(int *out_chipid)
{
	int fd, chipid, ret;

	if (wait_for_node("/dev/wmtdetect", 3000) < 0) {
		perror("[wmt_loader] /dev/wmtdetect not ready");
		return -1;
	}

	fd = open("/dev/wmtdetect", O_RDWR | O_NOCTTY);
	if (fd < 0) {
		perror("[wmt_loader] open /dev/wmtdetect");
		return -1;
	}

	chipid = ioctl(fd, COMBO_IOCTL_GET_SOC_CHIP_ID, 0);
	if (chipid <= 0) {
		fprintf(stderr, "[wmt_loader] GET_SOC_CHIP_ID returned %d, falling back to 0x6771\n",
			chipid);
		chipid = 0x6771;
	}
	printf("[wmt_loader] SoC chip_id=0x%04x\n", chipid);

	ret = ioctl(fd, COMBO_IOCTL_SET_CHIP_ID, chipid);
	if (ret < 0)
		perror("[wmt_loader] COMBO_IOCTL_SET_CHIP_ID");

	ret = ioctl(fd, COMBO_IOCTL_DO_MODULE_INIT, chipid);
	if (ret < 0) {
		perror("[wmt_loader] COMBO_IOCTL_DO_MODULE_INIT");
		close(fd);
		return -1;
	}
	printf("[wmt_loader] DO_MODULE_INIT ok (ret=%d)\n", ret);

	close(fd);
	if (out_chipid)
		*out_chipid = chipid;
	return 0;
}

static int configure_stpwmt(void)
{
	int fd, ret, count, patch_num = 0;
	char cfg_name[256];
	char patch_dir[256];
	struct wmt_patch_info patches[8];

	if (wait_for_node("/dev/stpwmt", 3000) < 0) {
		perror("[wmt_loader] /dev/stpwmt not ready");
		return -1;
	}

	fd = open("/dev/stpwmt", O_RDWR | O_NOCTTY);
	if (fd < 0) {
		perror("[wmt_loader] open /dev/stpwmt");
		return -1;
	}

	memset(cfg_name, 0, sizeof(cfg_name));
	snprintf(cfg_name, sizeof(cfg_name), "WMT_SOC.cfg");
	ret = ioctl(fd, WMT_IOCTL_WMT_CFG_NAME, cfg_name);
	if (ret < 0)
		perror("[wmt_loader] WMT_IOCTL_WMT_CFG_NAME");

	memset(patch_dir, 0, sizeof(patch_dir));
	snprintf(patch_dir, sizeof(patch_dir), FW_DIR "/");
	ret = ioctl(fd, WMT_IOCTL_SET_PATCH_NAME, patch_dir);
	if (ret < 0)
		perror("[wmt_loader] WMT_IOCTL_SET_PATCH_NAME");

	ret = ioctl(fd, WMT_IOCTL_SET_STP_MODE, MTK_STP_MODE_BTIF);
	if (ret < 0) {
		perror("[wmt_loader] WMT_IOCTL_SET_STP_MODE");
		close(fd);
		return -1;
	}
	printf("[wmt_loader] STP mode BTIF (0x%x) configured\n", MTK_STP_MODE_BTIF);

	count = parse_rom_patches(patches, 8, &patch_num);
	if (count > 0) {
		ret = ioctl(fd, WMT_IOCTL_SET_PATCH_NUM, patch_num);
		if (ret < 0) {
			perror("[wmt_loader] WMT_IOCTL_SET_PATCH_NUM");
		} else {
			for (int i = 0; i < count; i++) {
				ret = ioctl(fd, WMT_IOCTL_SET_PATCH_INFO, &patches[i]);
				if (ret < 0)
					perror("[wmt_loader] WMT_IOCTL_SET_PATCH_INFO");
			}
		}
	}

	return fd;
}

static void run_cmd_loop(int wmt_fd)
{
	struct pollfd pfd = { .fd = wmt_fd, .events = POLLIN };
	char cmd[260];

	while (1) {
		int pr = poll(&pfd, 1, -1);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pfd.revents & POLLIN) {
			ssize_t n = read(wmt_fd, cmd, sizeof(cmd) - 1);
			if (n > 0) {
				cmd[n] = '\0';
				printf("[wmt_loader] kernel cmd: %s\n", cmd);
				fflush(stdout);
				if (write(wmt_fd, "ok\n", 3) < 0)
					perror("[wmt_loader] write ok");
			}
		}
	}
}

static int trigger_wifi_power(int on)
{
	int fd;
	const char *val = on ? "1\n" : "0\n";

	if (wait_for_node("/dev/wmtWifi", 5000) < 0) {
		perror("[wmt_loader] /dev/wmtWifi not ready");
		return -1;
	}
	fd = open("/dev/wmtWifi", O_WRONLY);
	if (fd < 0) {
		perror("[wmt_loader] open /dev/wmtWifi");
		return -1;
	}
	if (write(fd, val, strlen(val)) < 0) {
		perror("[wmt_loader] write /dev/wmtWifi");
		close(fd);
		return -1;
	}
	close(fd);
	printf("[wmt_loader] wrote %c to /dev/wmtWifi\n", val[0]);
	return 0;
}

int main(int argc, char **argv)
{
	int chipid = 0;
	int wmt_fd;
	int do_wifi = 0;
	int daemonize = 0;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--wifi") == 0)
			do_wifi = 1;
		else if (strcmp(argv[i], "--daemon") == 0)
			daemonize = 1;
	}

	if (detect_and_init(&chipid) < 0)
		return 1;

	wmt_fd = configure_stpwmt();
	if (wmt_fd < 0)
		return 1;

	if (daemonize || do_wifi) {
		fflush(stdout);
		fflush(stderr);
		pid_t pid = fork();
		if (pid < 0) {
			perror("[wmt_loader] fork");
			close(wmt_fd);
			return 1;
		}
		if (pid == 0) {
			/* Child keeps /dev/stpwmt open and responds to kernel cmds */
			if (daemonize) {
				setsid();
				freopen("/dev/null", "r", stdin);
				freopen("/dev/null", "w", stdout);
				freopen("/dev/null", "w", stderr);
			}
			run_cmd_loop(wmt_fd);
			close(wmt_fd);
			_exit(0);
		}
		if (do_wifi) {
			if (trigger_wifi_power(1) < 0)
				return 1;
		}
		if (daemonize)
			return 0;
		/* Non-daemon --wifi keeps responder alive briefly unless signaled */
		usleep(200 * 1000);
		return 0;
	}

	close(wmt_fd);
	return 0;
}
