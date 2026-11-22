// 只读 O_DIRECT 4KB 随机读基准（不写设备，仅 pread）
// 用法: ./ssdbench /dev/nvme2n1 <range_GB> <reads_per_thread> <threads>
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>

static int fd;
static off_t range;
static int nthreads;
static int bs = 4096;

static inline uint64_t nsec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

typedef struct { int id; int n; double *lat; } arg_t;

static void *worker(void *p) {
    arg_t *a = (arg_t *)p;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, 4096)) return NULL;
    uint64_t st = 0x9E3779B97F4A7C15ull * (uint64_t)(a->id + 1) + 12345;
    for (int i = 0; i < a->n; i++) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        off_t off = (off_t)((st >> 17) % (uint64_t)(range / bs)) * bs;
        uint64_t t0 = nsec();
        ssize_t rc = pread(fd, buf, bs, off);
        uint64_t t1 = nsec();
        a->lat[i] = (double)(t1 - t0) / 1000.0;
        if (rc != bs) { /* 不重试，只统计 */ }
    }
    free(buf);
    return NULL;
}

static int cmpd(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s dev range_GB reads_per_thread threads bs\n", argv[0]); return 2; }
    const char *dev = argv[1];
    range = (off_t)atoll(argv[2]) << 30;
    int n = atoi(argv[3]);
    nthreads = atoi(argv[4]);
    bs = atoi(argv[5]);

    fd = open(dev, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }

    arg_t *args = calloc(nthreads, sizeof(arg_t));
    pthread_t *th = calloc(nthreads, sizeof(pthread_t));
    double *all = malloc(sizeof(double) * (size_t)nthreads * n);
    for (int i = 0; i < nthreads; i++) {
        args[i].id = i; args[i].n = n; args[i].lat = all + (size_t)i * n;
    }
    uint64_t t0 = nsec();
    for (int i = 0; i < nthreads; i++) pthread_create(&th[i], NULL, worker, &args[i]);
    for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
    uint64_t t1 = nsec();

    size_t total = (size_t)nthreads * n;
    qsort(all, total, sizeof(double), cmpd);
    double sum = 0;
    for (size_t i = 0; i < total; i++) sum += all[i];
    double wall = (double)(t1 - t0) / 1e9;
    printf("%-16s qd=%-3d bs=%-5d n=%-6zu  mean=%7.2fus  p50=%7.2fus  p99=%9.2fus  max=%9.2fus  iops=%9.0f\n",
           dev, nthreads, bs, total, sum / total, all[total / 2], all[(size_t)(total * 0.99)], all[total - 1],
           total / wall);
    close(fd);
    return 0;
}
