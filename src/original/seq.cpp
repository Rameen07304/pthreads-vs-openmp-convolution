// seq.cpp - SEQUENTIAL baseline: one thread, no parallelism. Everything else is compared against this.
#include "common.h"

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    Dataset d;
    if (!load_dataset(a.data, a.images, d)) return 1;

    std::vector<uint8_t> out(IMG_SIZE);
    uint64_t checksum = 0;

    double c0 = cpu_time_sec(), t0 = now_sec();          // ---- timed region starts ----
    for (int i = 0; i < d.n; i++) {
        filter_rows(d.img(i), out.data(), 0, H);
        checksum += image_sum(out.data());
    }
    double t1 = now_sec(), c1 = cpu_time_sec();           // ---- timed region ends ----

    if (a.save > 0) save_samples(d, a.save, "results");
    a.mode = "-"; a.gran = "-";
    report("seq", a, 1, d.n, t1 - t0, c1 - c0, checksum);
    return 0;
}
