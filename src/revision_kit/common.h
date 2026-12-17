// common.h - shared by seq.cpp, pth.cpp and omp.cpp
// Holds: dataset loader, the 5x5 Gaussian filter, timing helpers, result printing.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <sys/resource.h>
#include <sched.h>

constexpr int W = 500, H = 500, IMG_SIZE = W * H;

// ---- 5x5 Gaussian blur kernel (integer weights, they add up to 273) ----
static const int K[5][5] = {
    {1,  4,  7,  4, 1},
    {4, 16, 26, 16, 4},
    {7, 26, 41, 26, 7},
    {4, 16, 26, 16, 4},
    {1,  4,  7,  4, 1}};
constexpr int KSUM = 273;

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Filter output rows [row0, row1) of one image. in/out are W*H grayscale bytes.
// Borders: pixels outside the image reuse the nearest edge pixel.
// Every output pixel depends only on the INPUT image, so rows can be split freely.
static inline void filter_rows(const uint8_t* in, uint8_t* out, int row0, int row1) {
    for (int y = row0; y < row1; y++) {
        for (int x = 0; x < W; x++) {
            int sum = 0;
            for (int ky = -2; ky <= 2; ky++) {
                int yy = clampi(y + ky, 0, H - 1);
                for (int kx = -2; kx <= 2; kx++) {
                    int xx = clampi(x + kx, 0, W - 1);
                    sum += in[yy * W + xx] * K[ky + 2][kx + 2];
                }
            }
            out[y * W + x] = (uint8_t)(sum / KSUM);
        }
    }
}

// Sum of the bytes in rows [row0, row1) of an image. Each worker uses it on the part it just filtered.
static inline uint64_t rows_sum(const uint8_t* p, int row0, int row1) {
    uint64_t s = 0;
    for (int i = row0 * W; i < row1 * W; i++) s += p[i];
    return s;
}

// Sum of all bytes of an image. Used as a checksum so we can prove that
// sequential, pthread and OpenMP produce exactly the same filtered images.
static inline uint64_t image_sum(const uint8_t* p) { return rows_sum(p, 0, H); }

// ---- dataset: images are loaded into RAM once, BEFORE timing starts ----
struct Dataset {
    int n = 0;
    std::vector<uint8_t> px;
    const uint8_t* img(int i) const { return px.data() + (size_t)i * IMG_SIZE; }
};

// File format written by prep_dataset.py: 16-byte header ("IMG1", n, W, H) then n*W*H bytes.
static inline bool load_dataset(const std::string& path, int max_n, Dataset& d) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s (run prep_dataset.py first)\n", path.c_str()); return false; }
    char magic[4]; int32_t hdr[3];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "IMG1", 4) != 0 || fread(hdr, 4, 3, f) != 3 ||
        hdr[1] != W || hdr[2] != H) { fprintf(stderr, "bad dataset file\n"); fclose(f); return false; }
    int n = hdr[0];
    if (max_n > 0 && max_n < n) n = max_n;
    d.n = n;
    d.px.resize((size_t)n * IMG_SIZE);
    size_t got = fread(d.px.data(), 1, d.px.size(), f);
    fclose(f);
    if (got != d.px.size()) { fprintf(stderr, "dataset file is truncated\n"); return false; }
    return true;
}

// ---- timing: same clock for every program, so the comparison is fair ----
static inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// CPU seconds used by ALL threads of this process (user + system).
static inline double cpu_time_sec() {
    rusage r; getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6;
}

// ---- command line: --data file --images N --threads T --mode m --gran g --csv file --save K ----
struct Args {
    std::string data = "data/images.bin", csv, mode = "simple", gran = "images";
    int images = 0, threads = 4, save = 0;   // images=0 means "use the whole file"
    // ---- revision-kit options (defaults = original behaviour) ----
    std::string sched = "static";            // OpenMP static split: static | static1 | dynamic
    int pin = 0;                             // pthreads: 1 = pin thread t to logical CPU t
    int pool = 0;                            // pthreads --gran rows: 1 = persistent thread pool + barriers
    std::string tlog, crc;                   // per-thread work log file / per-image CRC32 file
};
static inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--data") a.data = v;
        else if (k == "--images") a.images = atoi(v.c_str());
        else if (k == "--threads") a.threads = atoi(v.c_str());
        else if (k == "--mode") a.mode = v;
        else if (k == "--gran") a.gran = v;
        else if (k == "--csv") a.csv = v;
        else if (k == "--save") a.save = atoi(v.c_str());
        else if (k == "--sched") a.sched = v;
        else if (k == "--pin") a.pin = atoi(v.c_str());
        else if (k == "--pool") a.pool = atoi(v.c_str());
        else if (k == "--tlog") a.tlog = v;
        else if (k == "--crc") a.crc = v;
        else fprintf(stderr, "unknown option %s\n", k.c_str());
    }
    return a;
}

// Reject bad command-line values early.
static inline bool check_args(const Args& a) {
    bool ok_mode = a.mode == "simple" || a.mode == "mutex" || a.mode == "combine";
    bool ok_gran = a.gran == "images" || a.gran == "rows";
    bool ok_sched = a.sched == "static" || a.sched == "static1" || a.sched == "dynamic";
    if (!ok_mode || !ok_gran || !ok_sched || a.threads < 1) {
        fprintf(stderr, "usage: --mode simple|mutex|combine  --gran images|rows  --threads N\n");
        return false;
    }
    return true;
}


// ---- revision kit: per-image CRC32 (standard CRC-32, same as Python zlib.crc32) ----
static inline uint32_t crc32_buf(const uint8_t* p, size_t n) {
    static uint32_t table[256]; static bool init = false;
    if (!init) { for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; table[i] = c; } init = true; }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
static inline void write_crc(const std::string& path, const std::vector<uint32_t>& v) {
    FILE* f = fopen(path.c_str(), "w"); if (!f) return;
    fprintf(f, "image,crc32\n"); for (size_t i = 0; i < v.size(); i++) fprintf(f, "%zu,%u\n", i, v[i]); fclose(f);
}

// ---- revision kit: per-thread work log (busy seconds, units done, which logical CPU it ran on) ----
struct alignas(64) TSlot { double busy = 0; long units = 0; long cpu[16] = {0}; };
struct TLog {
    bool on = false; std::vector<TSlot> s;
    void init(int T, bool enable) { on = enable; s.assign(T, TSlot()); }
    inline void add(int t, double dt) { TSlot& x = s[t]; x.busy += dt; x.units++; int c = sched_getcpu(); if (c >= 0 && c < 16) x.cpu[c]++; }
    void write(const std::string& path) const {
        FILE* f = fopen(path.c_str(), "w"); if (!f) return;
        fprintf(f, "thread,busy_s,units"); for (int c = 0; c < 16; c++) fprintf(f, ",cpu%d", c); fprintf(f, "\n");
        for (size_t t = 0; t < s.size(); t++) { fprintf(f, "%zu,%.6f,%ld", t, s[t].busy, s[t].units); for (int c = 0; c < 16; c++) fprintf(f, ",%ld", s[t].cpu[c]); fprintf(f, "\n"); }
        fclose(f);
    }
};
static TLog g_tlog;
static int g_seen_threads = 0;                 // thread count actually observed inside the parallel code

// Print one result line (and append it to a CSV file if --csv was given).
static inline void report(const char* prog, const Args& a, int threads, int n,
                          double wall, double cpu, uint64_t checksum) {
    double util = cpu / (wall * threads) * 100.0;   // % of the allocated cores that were really busy
    printf("%s mode=%s gran=%s threads=%d images=%d wall=%.3fs cpu=%.3fs util=%.0f%% checksum=%llu seen=%d\n",
           prog, a.mode.c_str(), a.gran.c_str(), threads, n, wall, cpu, util, (unsigned long long)checksum, g_seen_threads);
    if (!a.csv.empty()) {
        FILE* f = fopen(a.csv.c_str(), "a");
        if (f) {
            fprintf(f, "%s,%s,%s,%d,%d,%.6f,%.6f,%llu\n", prog, a.mode.c_str(), a.gran.c_str(),
                    threads, n, wall, cpu, (unsigned long long)checksum);
            fclose(f);
        }
    }
}

// Save first k original + filtered images as .pgm files (for the report/slides). Not timed.
static inline void save_samples(const Dataset& d, int k, const char* dir) {
    std::vector<uint8_t> out(IMG_SIZE);
    for (int i = 0; i < k && i < d.n; i++) {
        filter_rows(d.img(i), out.data(), 0, H);
        for (int pass = 0; pass < 2; pass++) {
            char name[256];
            snprintf(name, sizeof name, "%s/sample%d_%s.pgm", dir, i, pass ? "filtered" : "original");
            FILE* f = fopen(name, "wb");
            if (!f) continue;
            fprintf(f, "P5\n%d %d\n255\n", W, H);
            fwrite(pass ? out.data() : d.img(i), 1, IMG_SIZE, f);
            fclose(f);
        }
    }
}
