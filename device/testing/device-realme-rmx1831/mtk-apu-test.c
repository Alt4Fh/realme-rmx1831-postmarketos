#include "mtk_apu_user.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int8_t ref_requant(int32_t acc, int32_t mult, int32_t shift,
			  int32_t zp_out, int relu)
{
	int64_t prod = (int64_t)acc * (int64_t)mult;
	int32_t total_shift = 31 + shift;
	int64_t half = ((int64_t)1) << (total_shift - 1);
	int64_t scaled = (prod >= 0) ? ((prod + half) >> total_shift)
				     : -(((-prod) + half) >> total_shift);
	int32_t v = (int32_t)scaled + zp_out;
	if (relu && v < zp_out)
		v = zp_out;
	if (v < -128) v = -128;
	if (v > 127) v = 127;
	return (int8_t)v;
}

static int test_core_basic(mtk_apu_ctx_t *ctx, uint32_t core)
{
	printf("=== Testing Core %u ===\n", core);
	int on = mtk_apu_is_online(ctx, core);
	if (on <= 0) {
		fprintf(stderr, "FAIL: core %u offline (ret=%d)\n", core, on);
		return -1;
	}

	struct apu_info_reply i1 = {0}, i2 = {0};
	if (mtk_apu_get_info(ctx, core, &i1) < 0 || mtk_apu_get_info(ctx, core, &i2) < 0) {
		fprintf(stderr, "FAIL: core %u get_info\n", core);
		return -1;
	}
	printf("  [PASS] INFO: magic=0x%08x core=%u ver=0x%08x sram=0x%08x ccount_delta=%u jobs=%u\n",
	       i1.magic, i1.core_id, i1.fw_version, i1.sram_base,
	       i2.ccount - i1.ccount, i2.jobs_done);
	if (i1.magic != APU_FW_MAGIC || i1.core_id != core || i2.ccount == i1.ccount) {
		fprintf(stderr, "FAIL: core %u invalid info or frozen clock\n", core);
		return -1;
	}

	/* Inline buffer echo */
	uint8_t tx[64], rx[64];
	for (int i = 0; i < 64; i++)
		tx[i] = (uint8_t)(0xa5 ^ i);
	uint16_t out_sz = sizeof(rx), fw_res = 0;
	if (mtk_apu_exec(ctx, core, APU_CMD_COPY_INLINE, NULL, 0,
			 tx, sizeof(tx), rx, &out_sz, &fw_res, 5000) < 0 ||
	    fw_res != 0 || out_sz != sizeof(tx) || memcmp(tx, rx, sizeof(tx)) != 0) {
		fprintf(stderr, "FAIL: core %u inline copy\n", core);
		return -1;
	}
	printf("  [PASS] COPY_INLINE (64 B)\n");

	/* Large 1 MB GEM + IOMMU zero-copy roundtrip */
	const size_t sz = 1024U * 1024U;
	mtk_apu_bo_t *b0 = mtk_apu_bo_alloc(ctx, sz);
	mtk_apu_bo_t *b1 = mtk_apu_bo_alloc(ctx, sz);
	if (!b0 || !b1) {
		fprintf(stderr, "FAIL: GEM alloc\n");
		return -1;
	}
	for (size_t i = 0; i < sz; i++)
		((uint8_t *)b0->map)[i] = (uint8_t)((i * 7U + core) & 0xffU);
	memset(b1->map, 0, sz);

	mtk_apu_bo_t *pair[2] = { b0, b1 };
	double t0 = now_ms();
	if (mtk_apu_exec(ctx, core, APU_CMD_COPY_SHARED, pair, 2,
			 NULL, 0, NULL, NULL, &fw_res, 10000) < 0 ||
	    fw_res != 0) {
		fprintf(stderr, "FAIL: core %u COPY_SHARED 1MB\n", core);
		mtk_apu_bo_free(ctx, b0);
		mtk_apu_bo_free(ctx, b1);
		return -1;
	}
	double exec_ms = now_ms() - t0;
	double t1 = now_ms();
	if (memcmp(b0->map, b1->map, sz) != 0) {
		fprintf(stderr, "FAIL: core %u COPY_SHARED 1MB mismatch\n", core);
		mtk_apu_bo_free(ctx, b0);
		mtk_apu_bo_free(ctx, b1);
		return -1;
	}
	double verify_ms = now_ms() - t1;
	printf("  [PASS] COPY_SHARED 1 MiB (da0=0x%08llx -> da1=0x%08llx) exec=%.2f ms, host_verify=%.2f ms\n",
	       (unsigned long long)b0->da, (unsigned long long)b1->da, exec_ms, verify_ms);
	mtk_apu_bo_free(ctx, b0);
	mtk_apu_bo_free(ctx, b1);

	return 0;
}

static int test_gemm_and_conv(mtk_apu_ctx_t *ctx, uint32_t core)
{
	/* 1. INT8 GEMM (64x64x64) */
	uint32_t m = 64, n = 64, k = 64;
	int8_t *A = malloc(m * k), *B = malloc(k * n);
	int32_t *bias = malloc(n * 4);
	int8_t *C_apu = malloc(m * n), *C_ref = malloc(m * n);

	for (uint32_t i = 0; i < m * k; i++) A[i] = (int8_t)((int)(i % 31) - 15);
	for (uint32_t i = 0; i < k * n; i++) B[i] = (int8_t)((int)((i * 3) % 29) - 14);
	for (uint32_t j = 0; j < n; j++) bias[j] = (int32_t)(j * 17 - 300);

	int32_t zp_a = -3, zp_b = 2, zp_out = -12, mult = 0x50000000, shift = 7;
	for (uint32_t i = 0; i < m; i++) {
		for (uint32_t j = 0; j < n; j++) {
			int32_t acc = bias[j];
			for (uint32_t p = 0; p < k; p++)
				acc += ((int32_t)A[i * k + p] - zp_a) * ((int32_t)B[p * n + j] - zp_b);
			C_ref[i * n + j] = ref_requant(acc, mult, shift, zp_out, 1);
		}
	}

	uint32_t cyc = 0;
	double t0 = now_ms();
	if (mtk_apu_gemm_i8(ctx, core, A, B, bias, C_apu, m, n, k,
			    zp_a, zp_b, zp_out, mult, shift,
			    APU_GEMM_FLAG_RELU, &cyc) < 0 ||
	    memcmp(C_apu, C_ref, m * n) != 0) {
		fprintf(stderr, "FAIL: core %u GEMM_I8 mismatch\n", core);
		return -1;
	}
	printf("  [PASS] Core %u GEMM_I8 64x64x64 bit-exact (%u VP6 cycles, %.2f ms)\n",
	       core, cyc, now_ms() - t0);
	free(A); free(B); free(bias); free(C_apu); free(C_ref);

	/* 2. FP32 GEMM (32x32x32) */
	m = 32; n = 32; k = 32;
	float *fa = malloc(m * k * 4), *fb = malloc(k * n * 4), *fbias = malloc(n * 4);
	float *fc_apu = malloc(m * n * 4), *fc_ref = malloc(m * n * 4);
	for (uint32_t i = 0; i < m * k; i++) fa[i] = ((int)(i % 19) - 9) * 0.125f;
	for (uint32_t i = 0; i < k * n; i++) fb[i] = ((int)((i * 5) % 17) - 8) * 0.25f;
	for (uint32_t j = 0; j < n; j++) fbias[j] = (j - 10) * 0.05f;
	for (uint32_t i = 0; i < m; i++) {
		for (uint32_t j = 0; j < n; j++) {
			float acc = fbias[j];
			for (uint32_t p = 0; p < k; p++)
				acc += fa[i * k + p] * fb[p * n + j];
			if (acc < 0.0f) acc = 0.0f;
			fc_ref[i * n + j] = acc;
		}
	}
	t0 = now_ms();
	if (mtk_apu_gemm_f32(ctx, core, fa, fb, fbias, fc_apu, m, n, k,
			     APU_GEMM_FLAG_RELU, &cyc) < 0) {
		fprintf(stderr, "FAIL: core %u GEMM_F32 exec\n", core);
		return -1;
	}
	float max_err = 0.0f;
	for (uint32_t i = 0; i < m * n; i++) {
		float e = fabsf(fc_apu[i] - fc_ref[i]);
		if (e > max_err) max_err = e;
	}
	if (max_err > 1e-4f) {
		fprintf(stderr, "FAIL: core %u GEMM_F32 max_err=%g\n", core, max_err);
		return -1;
	}
	printf("  [PASS] Core %u GEMM_F32 32x32x32 (max_err=%g, %u cycles, %.2f ms)\n",
	       core, max_err, cyc, now_ms() - t0);
	free(fa); free(fb); free(fbias); free(fc_apu); free(fc_ref);

	/* 3. INT8 Conv2D (16x16x8, 3x3 -> 16x16x16, pad=1) */
	struct apu_conv2d_i8_args ccfg = {
		.in_h = 16, .in_w = 16, .in_c = 8,
		.out_h = 16, .out_w = 16, .out_c = 16,
		.kh = 3, .kw = 3, .stride_h = 1, .stride_w = 1,
		.pad_top = 1, .pad_left = 1,
		.zp_in = -2, .zp_filt = 0, .zp_out = -10,
		.mult = 0x48000000, .shift = 6,
		.flags = APU_GEMM_FLAG_RELU, .has_bias = 1,
	};
	int8_t *cin = malloc(16 * 16 * 8);
	int8_t *cflt = malloc(16 * 3 * 3 * 8);
	int32_t *cbias = malloc(16 * 4);
	int8_t *cout_apu = malloc(16 * 16 * 16);
	int8_t *cout_ref = malloc(16 * 16 * 16);

	for (size_t i = 0; i < 16 * 16 * 8; i++) cin[i] = (int8_t)((i % 23) - 11);
	for (size_t i = 0; i < 16 * 3 * 3 * 8; i++) cflt[i] = (int8_t)(((i * 7) % 15) - 7);
	for (size_t i = 0; i < 16; i++) cbias[i] = (int32_t)(i * 31 - 120);

	for (uint32_t oy = 0; oy < ccfg.out_h; oy++) {
		for (uint32_t ox = 0; ox < ccfg.out_w; ox++) {
			for (uint32_t oc = 0; oc < ccfg.out_c; oc++) {
				int32_t acc = cbias[oc];
				for (uint32_t ky = 0; ky < ccfg.kh; ky++) {
					int32_t iy = (int32_t)oy - (int32_t)ccfg.pad_top + (int32_t)ky;
					if (iy < 0 || (uint32_t)iy >= ccfg.in_h) continue;
					for (uint32_t kx = 0; kx < ccfg.kw; kx++) {
						int32_t ix = (int32_t)ox - (int32_t)ccfg.pad_left + (int32_t)kx;
						if (ix < 0 || (uint32_t)ix >= ccfg.in_w) continue;
						for (uint32_t ic = 0; ic < ccfg.in_c; ic++) {
							int32_t iv = cin[(iy * ccfg.in_w + ix) * ccfg.in_c + ic];
							int32_t fv = cflt[((oc * 3 + ky) * 3 + kx) * ccfg.in_c + ic];
							acc += (iv - ccfg.zp_in) * (fv - ccfg.zp_filt);
						}
					}
				}
				cout_ref[(oy * ccfg.out_w + ox) * ccfg.out_c + oc] =
					ref_requant(acc, ccfg.mult, ccfg.shift, ccfg.zp_out, 1);
			}
		}
	}
	t0 = now_ms();
	if (mtk_apu_conv2d_i8(ctx, core, cin, cflt, cbias, cout_apu, &ccfg, 0, &cyc) < 0 ||
	    memcmp(cout_apu, cout_ref, 16 * 16 * 16) != 0) {
		fprintf(stderr, "FAIL: core %u CONV2D_I8 mismatch\n", core);
		return -1;
	}
	printf("  [PASS] Core %u CONV2D_I8 16x16x8->16x16x16 (3x3) bit-exact (%u cycles, %.2f ms)\n",
	       core, cyc, now_ms() - t0);

	/* 4. EXEC_GRAPH + TCM_PINGPONG: CONV2D -> MAXPOOL_I8 -> LUT_I8 -> ADD_I8 */
	mtk_apu_bo_t *bo_steps = mtk_apu_bo_alloc(ctx, 4 * sizeof(struct apu_graph_step));
	mtk_apu_bo_t *bo_w = mtk_apu_bo_alloc(ctx, 16 * 3 * 3 * 8 + 16 * 4 + 256);
	mtk_apu_bo_t *bo_pp0 = mtk_apu_bo_alloc(ctx, 4096);
	mtk_apu_bo_t *bo_pp1 = mtk_apu_bo_alloc(ctx, 4096);
	if (!bo_steps || !bo_w || !bo_pp0 || !bo_pp1) {
		fprintf(stderr, "FAIL: core %u EXEC_GRAPH alloc\n", core);
		return -1;
	}
	int8_t lut[256];
	for (int i = 0; i < 256; i++) {
		int x = i - 128;
		lut[i] = (int8_t)(x >= 0 ? (x > 64 ? 64 : x) : (x / 4));
	}
	memcpy(bo_w->map, cflt, 16 * 3 * 3 * 8);
	memcpy((uint8_t *)bo_w->map + 16 * 3 * 3 * 8, cbias, 16 * 4);
	memcpy((uint8_t *)bo_w->map + 16 * 3 * 3 * 8 + 16 * 4, lut, 256);
	memcpy(bo_pp0->map, cin, 16 * 16 * 8);

	struct apu_graph_step steps[4];
	memset(steps, 0, sizeof(steps));
	steps[0].op = APU_GRAPH_OP_CONV2D_I8;
	steps[0].a_bo = 2;
	steps[0].b_bo = 1;
	steps[0].c_bo = 3;
	steps[0].bias_bo = 1;
	steps[0].bias_off = 16 * 3 * 3 * 8;
	steps[0].qparams_bo = APU_GRAPH_BO_NONE;
	steps[0].u.conv = ccfg;

	steps[1].op = APU_GRAPH_OP_MAXPOOL_I8;
	steps[1].a_bo = 3;
	steps[1].b_bo = APU_GRAPH_BO_NONE;
	steps[1].c_bo = 2;
	steps[1].bias_bo = APU_GRAPH_BO_NONE;
	steps[1].qparams_bo = APU_GRAPH_BO_NONE;
	steps[1].u.avgpool.in_h = 16;
	steps[1].u.avgpool.in_w = 16;
	steps[1].u.avgpool.in_c = 16;
	steps[1].u.avgpool.out_h = 8;
	steps[1].u.avgpool.out_w = 8;
	steps[1].u.avgpool.kh = 2;
	steps[1].u.avgpool.kw = 2;
	steps[1].u.avgpool.stride_h = 2;
	steps[1].u.avgpool.stride_w = 2;

	steps[2].op = APU_GRAPH_OP_LUT_I8;
	steps[2].a_bo = 2;
	steps[2].b_bo = 1;
	steps[2].b_off = 16 * 3 * 3 * 8 + 16 * 4;
	steps[2].c_bo = 3;
	steps[2].bias_bo = APU_GRAPH_BO_NONE;
	steps[2].qparams_bo = APU_GRAPH_BO_NONE;
	steps[2].u.lut.count = 8 * 8 * 16;

	steps[3].op = APU_GRAPH_OP_ADD_I8;
	steps[3].a_bo = 3;
	steps[3].b_bo = 2;
	steps[3].c_bo = 3;
	steps[3].bias_bo = APU_GRAPH_BO_NONE;
	steps[3].qparams_bo = APU_GRAPH_BO_NONE;
	steps[3].u.add.count = 8 * 8 * 16;
	steps[3].u.add.zp_a = 0;
	steps[3].u.add.zp_b = -4;
	steps[3].u.add.zp_out = 2;
	steps[3].u.add.mult_a = 0x50000000;
	steps[3].u.add.mult_b = 0x30000000;
	steps[3].u.add.shift = 1;
	steps[3].u.add.flags = APU_GEMM_FLAG_RELU;

	memcpy(bo_steps->map, steps, sizeof(steps));
	mtk_apu_bo_t *gbos[3] = { bo_w, bo_pp0, bo_pp1 };
	t0 = now_ms();
	if (mtk_apu_exec_graph(ctx, core, bo_steps, 4, gbos, 3,
			       APU_GRAPH_FLAG_TCM_PINGPONG, &cyc, 10000) < 0) {
		fprintf(stderr, "FAIL: core %u EXEC_GRAPH exec\n", core);
		return -1;
	}
	double g_ms = now_ms() - t0;
	const int8_t *gout = (const int8_t *)bo_pp1->map;
	int64_t add_half = 1LL << (31 + steps[3].u.add.shift - 1);
	for (uint32_t oy = 0; oy < 8; oy++) {
		for (uint32_t ox = 0; ox < 8; ox++) {
			for (uint32_t ch = 0; ch < 16; ch++) {
				int8_t pool_ref = -128;
				for (uint32_t ky = 0; ky < 2; ky++) {
					for (uint32_t kx = 0; kx < 2; kx++) {
						int8_t v = cout_ref[((oy * 2 + ky) * 16 + (ox * 2 + kx)) * 16 + ch];
						if ((ky == 0 && kx == 0) || v > pool_ref)
							pool_ref = v;
					}
				}
				int8_t lut_ref = lut[(int)pool_ref + 128];
				int64_t sum = (int64_t)((int)lut_ref - steps[3].u.add.zp_a) * steps[3].u.add.mult_a +
					      (int64_t)((int)pool_ref - steps[3].u.add.zp_b) * steps[3].u.add.mult_b;
				int32_t q = (sum >= 0) ? (int32_t)((sum + add_half) >> 32)
						       : -(int32_t)(((-sum) + add_half) >> 32);
				q += steps[3].u.add.zp_out;
				if (q < steps[3].u.add.zp_out) q = steps[3].u.add.zp_out;
				if (q < -128) q = -128; else if (q > 127) q = 127;
				if (gout[(oy * 8 + ox) * 16 + ch] != (int8_t)q) {
					fprintf(stderr, "FAIL: core %u EXEC_GRAPH MAXPOOL+LUT+ADD mismatch (%d != %d)\n",
						core, gout[(oy * 8 + ox) * 16 + ch], q);
					return -1;
				}
			}
		}
	}
	printf("  [PASS] Core %u EXEC_GRAPH(CONV2D+MAXPOOL+LUT+ADD_I8 TCM) bit-exact (%u cycles, %.2f ms)\n",
	       core, cyc, g_ms);

	mtk_apu_bo_free(ctx, bo_steps);
	mtk_apu_bo_free(ctx, bo_w);
	mtk_apu_bo_free(ctx, bo_pp0);
	mtk_apu_bo_free(ctx, bo_pp1);
	free(cin); free(cflt); free(cbias); free(cout_apu); free(cout_ref);

	return 0;
}

struct parallel_arg {
	mtk_apu_ctx_t *ctx;
	uint32_t core;
	int rc;
};

static void *parallel_worker(void *p)
{
	struct parallel_arg *a = p;
	a->rc = test_gemm_and_conv(a->ctx, a->core);
	return NULL;
}

static int test_new_ops_and_dual(mtk_apu_ctx_t *ctx)
{
	printf("=== Testing MUL_I8 / SOFTMAX_I8 / CONCAT_I8 & Dual-Core Frame Split ===\n");

	/* 1. Graph ops: CONCAT_I8 + MUL_I8 (broadcast) + SOFTMAX_I8 on Core 0 */
	const uint32_t hw = 16;
	const uint32_t c1 = 8, c2 = 8, c_tot = c1 + c2;
	mtk_apu_bo_t *bo_a = mtk_apu_bo_alloc(ctx, hw * c1);
	mtk_apu_bo_t *bo_b = mtk_apu_bo_alloc(ctx, hw * c2);
	mtk_apu_bo_t *bo_cat = mtk_apu_bo_alloc(ctx, hw * c_tot);
	mtk_apu_bo_t *bo_sc = mtk_apu_bo_alloc(ctx, c_tot + 256 * 4);
	mtk_apu_bo_t *bo_out = mtk_apu_bo_alloc(ctx, hw * c_tot);
	mtk_apu_bo_t *bo_steps = mtk_apu_bo_alloc(ctx, 3 * sizeof(struct apu_graph_step));
	if (!bo_a || !bo_b || !bo_cat || !bo_sc || !bo_out || !bo_steps)
		return -1;

	int8_t *pa = bo_a->map, *pb = bo_b->map, *psc = bo_sc->map;
	for (uint32_t i = 0; i < hw * c1; i++)
		pa[i] = (int8_t)(((int)(i * 7) % 61) - 30);
	for (uint32_t i = 0; i < hw * c2; i++)
		pb[i] = (int8_t)(((int)(i * 11) % 61) - 30);
	for (uint32_t i = 0; i < c_tot; i++)
		psc[i] = (int8_t)(8 + (int)(i % 9));
	uint32_t *exp_lut = (uint32_t *)((uint8_t *)bo_sc->map + c_tot);
	for (int d = 0; d < 256; d++)
		exp_lut[d] = (uint32_t)llround(65536.0 * exp(-(double)d * 0.1));

	struct apu_graph_step gsteps[3];
	memset(gsteps, 0, sizeof(gsteps));
	gsteps[0].op = APU_GRAPH_OP_CONCAT_I8;
	gsteps[0].a_bo = 1;
	gsteps[0].b_bo = 2;
	gsteps[0].c_bo = 3;
	gsteps[0].bias_bo = APU_GRAPH_BO_NONE;
	gsteps[0].qparams_bo = APU_GRAPH_BO_NONE;
	gsteps[0].u.concat.outer = hw;
	gsteps[0].u.concat.a_bytes = c1;
	gsteps[0].u.concat.b_bytes = c2;

	gsteps[1].op = APU_GRAPH_OP_MUL_I8;
	gsteps[1].a_bo = 3;
	gsteps[1].b_bo = 4;
	gsteps[1].c_bo = 3;
	gsteps[1].bias_bo = APU_GRAPH_BO_NONE;
	gsteps[1].qparams_bo = APU_GRAPH_BO_NONE;
	gsteps[1].u.mul.count = hw * c_tot;
	gsteps[1].u.mul.b_count = c_tot;
	gsteps[1].u.mul.zp_a = 0;
	gsteps[1].u.mul.zp_b = 0;
	gsteps[1].u.mul.zp_out = 0;
	gsteps[1].u.mul.mult = 0x40000000;
	gsteps[1].u.mul.shift = 4;

	gsteps[2].op = APU_GRAPH_OP_SOFTMAX_I8;
	gsteps[2].a_bo = 3;
	gsteps[2].b_bo = 4;
	gsteps[2].b_off = c_tot;
	gsteps[2].c_bo = 5;
	gsteps[2].bias_bo = APU_GRAPH_BO_NONE;
	gsteps[2].qparams_bo = APU_GRAPH_BO_NONE;
	gsteps[2].u.softmax.outer = hw;
	gsteps[2].u.softmax.dim = c_tot;
	gsteps[2].u.softmax.zp_out = -128;

	memcpy(bo_steps->map, gsteps, sizeof(gsteps));
	mtk_apu_bo_t *dbos[5] = { bo_a, bo_b, bo_cat, bo_sc, bo_out };
	uint32_t cyc = 0;
	if (mtk_apu_exec_graph(ctx, 0, bo_steps, 3, dbos, 5, 0, &cyc, 10000) < 0) {
		fprintf(stderr, "FAIL: CONCAT+MUL+SOFTMAX graph failed\n");
		return -1;
	}

	const int8_t *got = bo_out->map;
	for (uint32_t r = 0; r < hw; r++) {
		int8_t row_mul[16];
		double row_exp[16], sum_e = 0.0;
		int max_v = -128;
		for (uint32_t j = 0; j < c_tot; j++) {
			int32_t av = (j < c1) ? pa[r * c1 + j] : pb[r * c2 + (j - c1)];
			int32_t prod = av * (int32_t)psc[j];
			row_mul[j] = ref_requant(prod, 0x40000000, 4, 0, 0);
			if (row_mul[j] > max_v)
				max_v = row_mul[j];
		}
		for (uint32_t j = 0; j < c_tot; j++) {
			row_exp[j] = exp(-(double)(max_v - row_mul[j]) * 0.1);
			sum_e += row_exp[j];
		}
		for (uint32_t j = 0; j < c_tot; j++) {
			int32_t ref_q = (int32_t)llround((row_exp[j] / sum_e) * 256.0) - 128;
			if (ref_q < -128) ref_q = -128;
			if (ref_q > 127) ref_q = 127;
			int diff = abs((int)got[r * c_tot + j] - ref_q);
			if (diff > 1) {
				fprintf(stderr, "FAIL: CONCAT+MUL+SOFTMAX mismatch at (%u,%u): %d vs %d\n",
					r, j, got[r * c_tot + j], ref_q);
				return -1;
			}
		}
	}
	printf("  [PASS] Core 0 EXEC_GRAPH(CONCAT_I8+MUL_I8_bcast+SOFTMAX_I8) (%u cycles)\n", cyc);
	mtk_apu_bo_free(ctx, bo_a); mtk_apu_bo_free(ctx, bo_b);
	mtk_apu_bo_free(ctx, bo_cat); mtk_apu_bo_free(ctx, bo_sc);
	mtk_apu_bo_free(ctx, bo_out); mtk_apu_bo_free(ctx, bo_steps);

	/* 2. Single-frame dual-core Conv2D spatial split (32x32x16 -> 32x32x32) */
	struct apu_conv2d_i8_args dcfg = {
		.in_h = 32, .in_w = 32, .in_c = 16,
		.out_h = 32, .out_w = 32, .out_c = 32,
		.kh = 3, .kw = 3, .stride_h = 1, .stride_w = 1,
		.pad_top = 1, .pad_left = 1,
		.zp_in = -3, .zp_filt = 0, .zp_out = -12,
		.mult = 0x44000000, .shift = 7,
		.flags = APU_GEMM_FLAG_RELU, .has_bias = 1,
	};
	int8_t *din = malloc(32 * 32 * 16);
	int8_t *dflt = malloc(32 * 3 * 3 * 16);
	int32_t *dbias = malloc(32 * 4);
	int8_t *dout_1c = malloc(32 * 32 * 32);
	int8_t *dout_2c = malloc(32 * 32 * 32);
	for (size_t i = 0; i < 32 * 32 * 16; i++) din[i] = (int8_t)((i * 5) % 43 - 21);
	for (size_t i = 0; i < 32 * 3 * 3 * 16; i++) dflt[i] = (int8_t)((i * 3) % 17 - 8);
	for (size_t i = 0; i < 32; i++) dbias[i] = (int32_t)(i * 19 - 100);

	uint32_t cyc0 = 0, cyc1 = 0;
	double t0 = now_ms();
	if (mtk_apu_conv2d_i8(ctx, 0, din, dflt, dbias, dout_1c, &dcfg, 0, &cyc) < 0)
		return -1;
	double ms_1c = now_ms() - t0;
	t0 = now_ms();
	if (mtk_apu_conv2d_i8_dual(ctx, din, dflt, dbias, dout_2c, &dcfg, 0, &cyc0, &cyc1) < 0)
		return -1;
	double ms_2c = now_ms() - t0;
	if (memcmp(dout_1c, dout_2c, 32 * 32 * 32) != 0) {
		fprintf(stderr, "FAIL: conv2d_i8_dual mismatch vs 1C\n");
		return -1;
	}
	printf("  [PASS] Single-frame CONV2D_I8 dual-core bit-exact | 1C=%.2f ms (%u cyc) | 2C=%.2f ms (%u/%u cyc, %.2fx)\n",
	       ms_1c, cyc, ms_2c, cyc0, cyc1, ms_1c / ms_2c);

	/* 3. Single-frame dual-core GEMM_I8 row split (64x64x64) */
	int8_t *ga = malloc(64 * 64), *gb = malloc(64 * 64);
	int32_t *gbias = malloc(64 * 4);
	int8_t *gc1 = malloc(64 * 64), *gc2 = malloc(64 * 64);
	for (size_t i = 0; i < 64 * 64; i++) {
		ga[i] = (int8_t)((i * 7) % 31 - 15);
		gb[i] = (int8_t)((i * 11) % 29 - 14);
	}
	for (size_t i = 0; i < 64; i++) gbias[i] = (int32_t)(i * 13 - 200);
	if (mtk_apu_gemm_i8(ctx, 0, ga, gb, gbias, gc1, 64, 64, 64,
			    0, 0, -5, 0x48000000, 6, APU_GEMM_FLAG_RELU, &cyc) < 0 ||
	    mtk_apu_gemm_i8_dual(ctx, ga, gb, gbias, gc2, 64, 64, 64,
				 0, 0, -5, 0x48000000, 6, APU_GEMM_FLAG_RELU, &cyc0, &cyc1) < 0 ||
	    memcmp(gc1, gc2, 64 * 64) != 0) {
		fprintf(stderr, "FAIL: gemm_i8_dual mismatch\n");
		return -1;
	}
	printf("  [PASS] Single-frame GEMM_I8 dual-core 64x64x64 bit-exact (%u / %u cyc)\n", cyc0, cyc1);

	free(din); free(dflt); free(dbias); free(dout_1c); free(dout_2c);
	free(ga); free(gb); free(gbias); free(gc1); free(gc2);
	return 0;
}

int main(void)
{
	mtk_apu_ctx_t *ctx = mtk_apu_open();
	if (!ctx) {
		perror("mtk_apu_open");
		return 1;
	}

	for (uint32_t c = 0; c < 2; c++) {
		if (test_core_basic(ctx, c) < 0 || test_gemm_and_conv(ctx, c) < 0) {
			mtk_apu_close(ctx);
			return 1;
		}
	}
	if (test_new_ops_and_dual(ctx) < 0) {
		mtk_apu_close(ctx);
		return 1;
	}

	printf("=== Testing Concurrent Dual-Core Execution ===\n");
	struct parallel_arg args[2] = {
		{ .ctx = ctx, .core = 0, .rc = -1 },
		{ .ctx = ctx, .core = 1, .rc = -1 },
	};
	pthread_t th[2];
	double t0 = now_ms();
	pthread_create(&th[0], NULL, parallel_worker, &args[0]);
	pthread_create(&th[1], NULL, parallel_worker, &args[1]);
	pthread_join(th[0], NULL);
	pthread_join(th[1], NULL);
	if (args[0].rc != 0 || args[1].rc != 0) {
		fprintf(stderr, "FAIL: parallel dual-core execution\n");
		mtk_apu_close(ctx);
		return 1;
	}
	printf("ALL TESTS PASSED (dual-core parallel batch %.2f ms)\n", now_ms() - t0);

	mtk_apu_close(ctx);
	return 0;
}
