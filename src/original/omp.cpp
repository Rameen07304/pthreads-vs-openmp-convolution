// omp.cpp - OpenMP version. We only describe WHAT is parallel; the OpenMP runtime creates and manages the threads.
//   --mode simple  : '#pragma omp for schedule(static)' + reduction - no explicit locks in our code
//   --mode mutex   : dynamic split with a shared counter and a shared total, both inside '#pragma omp critical'
//   --mode combine : static split + ONE '#pragma omp critical' per thread to merge its result at the end
//   --gran images / rows : same meaning as in pth.cpp
#include "common.h"
#include <omp.h>

constexpr int CHUNK = 10;                       // rows per grab in mutex mode with --gran rows

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    Dataset d;
    if (!check_args(a) || !load_dataset(a.data, a.images, d)) return 1;
    const int T = a.threads;
    omp_set_num_threads(T);
    const bool by_images = a.gran == "images";
    uint64_t total = 0;
    std::vector<uint8_t> shared_out(IMG_SIZE);      // used by --gran rows (threads write different rows)

    double c0 = cpu_time_sec(), t0 = now_sec();          // ---- timed region starts ----
    if (by_images) {
        if (a.mode == "simple") {
            uint64_t sum = 0;
            #pragma omp parallel reduction(+:sum)
            {
                std::vector<uint8_t> out(IMG_SIZE);
                #pragma omp for schedule(static)
                for (int i = 0; i < d.n; i++) {
                    filter_rows(d.img(i), out.data(), 0, H);
                    sum += image_sum(out.data());
                }
            }
            total = sum;
        } else if (a.mode == "mutex") {
            int next = 0;
            #pragma omp parallel
            {
                std::vector<uint8_t> out(IMG_SIZE);
                while (true) {
                    int i;
                    #pragma omp critical(next_lock)
                    { i = next++; }
                    if (i >= d.n) break;
                    filter_rows(d.img(i), out.data(), 0, H);
                    uint64_t s = image_sum(out.data());
                    #pragma omp critical(total_lock)
                    { total += s; }
                }
            }
        } else {                                          // combine
            #pragma omp parallel
            {
                std::vector<uint8_t> out(IMG_SIZE);
                uint64_t local = 0;
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < d.n; i++) {
                    filter_rows(d.img(i), out.data(), 0, H);
                    local += image_sum(out.data());
                }
                #pragma omp critical(total_lock)
                { total += local; }
            }
        }
    } else {                                              // granularity = rows: one parallel region PER image
        for (int img = 0; img < d.n; img++) {
            const uint8_t* in = d.img(img);
            uint8_t* out = shared_out.data();
            if (a.mode == "simple") {
                uint64_t sum = 0;
                #pragma omp parallel for schedule(static) reduction(+:sum)
                for (int y = 0; y < H; y++) {
                    filter_rows(in, out, y, y + 1);
                    sum += rows_sum(out, y, y + 1);
                }
                total += sum;
            } else if (a.mode == "mutex") {
                int next = 0;
                #pragma omp parallel
                {
                    while (true) {
                        int r;
                        #pragma omp critical(next_lock)
                        { r = next; next += CHUNK; }
                        if (r >= H) break;
                        int r1 = r + CHUNK < H ? r + CHUNK : H;
                        filter_rows(in, out, r, r1);
                        uint64_t s = rows_sum(out, r, r1);
                        #pragma omp critical(total_lock)
                        { total += s; }
                    }
                }
            } else {                                      // combine
                #pragma omp parallel
                {
                    uint64_t local = 0;
                    #pragma omp for schedule(static) nowait
                    for (int y = 0; y < H; y++) {
                        filter_rows(in, out, y, y + 1);
                        local += rows_sum(out, y, y + 1);
                    }
                    #pragma omp critical(total_lock)
                    { total += local; }
                }
            }
        }
    }
    double t1 = now_sec(), c1 = cpu_time_sec();            // ---- timed region ends ----

    report("openmp", a, T, d.n, t1 - t0, c1 - c0, total);
    return 0;
}
