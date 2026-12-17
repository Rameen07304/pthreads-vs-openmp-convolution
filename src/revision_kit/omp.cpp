// omp.cpp - OpenMP version. We only describe WHAT is parallel; the OpenMP runtime creates and manages the threads.
//   --mode simple  : '#pragma omp for schedule(static)' + reduction - no explicit locks in our code
//   --mode mutex   : dynamic split with a shared counter and a shared total, both inside '#pragma omp critical'
//   --mode combine : static split + ONE '#pragma omp critical' per thread to merge its result at the end
//                    (called "Final-lock" in the revised paper)
//   --gran images / rows : same meaning as in pth.cpp
// Revision-kit options (off by default, so default runs behave exactly like the original program):
//   --sched static1|dynamic : --gran images, simple/combine only: schedule(static,1) or schedule(dynamic,1)
//   --tlog file / --crc file : per-thread work log / per-image CRC32 (written after the timed region)
//   Thread placement is tested with the standard variables OMP_PROC_BIND, OMP_PLACES, OMP_WAIT_POLICY.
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
    const bool do_crc = !a.crc.empty(), do_log = !a.tlog.empty();
    std::vector<uint32_t> crcs(do_crc ? d.n : 0);
    g_tlog.init(T, do_log);
    const bool runtime_sched = a.sched != "static";
    if (a.sched == "static1") omp_set_schedule(omp_sched_static, 1);
    if (a.sched == "dynamic") omp_set_schedule(omp_sched_dynamic, 1);
    int seen = 0;

    // one image, used by the images-granularity loops
    auto one_image = [&](int i, uint8_t* out) -> uint64_t {
        double t = do_log ? now_sec() : 0;
        filter_rows(d.img(i), out, 0, H);
        uint64_t s = image_sum(out);
        if (do_log) g_tlog.add(omp_get_thread_num(), now_sec() - t);
        if (do_crc) crcs[i] = crc32_buf(out, IMG_SIZE);
        return s;
    };

    double c0 = cpu_time_sec(), t0 = now_sec();          // ---- timed region starts ----
    if (by_images) {
        if (a.mode == "simple") {
            uint64_t sum = 0;
            #pragma omp parallel reduction(+:sum)
            {
                if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                std::vector<uint8_t> out(IMG_SIZE);
                if (!runtime_sched) {
                    #pragma omp for schedule(static)
                    for (int i = 0; i < d.n; i++) sum += one_image(i, out.data());
                } else {
                    #pragma omp for schedule(runtime)
                    for (int i = 0; i < d.n; i++) sum += one_image(i, out.data());
                }
            }
            total = sum;
        } else if (a.mode == "mutex") {
            int next = 0;
            #pragma omp parallel
            {
                if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                std::vector<uint8_t> out(IMG_SIZE);
                while (true) {
                    int i;
                    #pragma omp critical(next_lock)
                    { i = next++; }
                    if (i >= d.n) break;
                    uint64_t s = one_image(i, out.data());
                    #pragma omp critical(total_lock)
                    { total += s; }
                }
            }
        } else {                                          // combine
            #pragma omp parallel
            {
                if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                std::vector<uint8_t> out(IMG_SIZE);
                uint64_t local = 0;
                if (!runtime_sched) {
                    #pragma omp for schedule(static) nowait
                    for (int i = 0; i < d.n; i++) local += one_image(i, out.data());
                } else {
                    #pragma omp for schedule(runtime) nowait
                    for (int i = 0; i < d.n; i++) local += one_image(i, out.data());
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
                #pragma omp parallel reduction(+:sum)
                {
                    if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                    double t = do_log ? now_sec() : 0;
                    #pragma omp for schedule(static) nowait
                    for (int y = 0; y < H; y++) {
                        filter_rows(in, out, y, y + 1);
                        sum += rows_sum(out, y, y + 1);
                    }
                    if (do_log) g_tlog.add(omp_get_thread_num(), now_sec() - t);
                }
                total += sum;
            } else if (a.mode == "mutex") {
                int next = 0;
                #pragma omp parallel
                {
                    if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                    while (true) {
                        int r;
                        #pragma omp critical(next_lock)
                        { r = next; next += CHUNK; }
                        if (r >= H) break;
                        int r1 = r + CHUNK < H ? r + CHUNK : H;
                        double t = do_log ? now_sec() : 0;
                        filter_rows(in, out, r, r1);
                        uint64_t s = rows_sum(out, r, r1);
                        if (do_log) g_tlog.add(omp_get_thread_num(), now_sec() - t);
                        #pragma omp critical(total_lock)
                        { total += s; }
                    }
                }
            } else {                                      // combine
                #pragma omp parallel
                {
                    if (omp_get_thread_num() == 0) seen = omp_get_num_threads();
                    uint64_t local = 0;
                    double t = do_log ? now_sec() : 0;
                    #pragma omp for schedule(static) nowait
                    for (int y = 0; y < H; y++) {
                        filter_rows(in, out, y, y + 1);
                        local += rows_sum(out, y, y + 1);
                    }
                    if (do_log) g_tlog.add(omp_get_thread_num(), now_sec() - t);
                    #pragma omp critical(total_lock)
                    { total += local; }
                }
            }
            if (do_crc) crcs[img] = crc32_buf(out, IMG_SIZE);
        }
    }
    double t1 = now_sec(), c1 = cpu_time_sec();            // ---- timed region ends ----

    g_seen_threads = seen;
    if (do_crc) write_crc(a.crc, crcs);
    if (do_log) g_tlog.write(a.tlog);
    report("openmp", a, T, d.n, t1 - t0, c1 - c0, total);
    return 0;
}
