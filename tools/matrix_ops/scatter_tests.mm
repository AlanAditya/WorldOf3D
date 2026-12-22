// Standalone Objective-C++ tests for matrix::scatter on 64-bit values, which Metal has no kernel for:
// eval_metal throws, and must leave nothing behind when it does.
// Link against the matrix standalone target.
#include "matrix.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

static int failures = 0;

static void check(const std::string& name, bool ok) {
    if (ok) return;
    printf("FAIL %s\n", name.c_str());
    failures++;
}

static bool metal_throws(matrix& m) {
    try { m.eval_metal(); } catch (const std::runtime_error&) { return true; }
    return false;
}

static bool equals(matrix m, const std::vector<int>& want) {
    m = m.astype(dtype::Int32, true);
    m.eval_cpu();
    return m.total_size == want.size() && !memcmp(m.buffer, want.data(), want.size() * sizeof(int));
}

int main() { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);   // keep the failures printed so far if a check crashes
    const std::vector<std::pair<ScatterMode, std::vector<int>>> modes = {
        {ScatterMode::SET, {3, 7, 3, 2}}, {ScatterMode::ADD, {3, 10, 3, 5}}, {ScatterMode::PROD, {3, 21, 3, 6}},
        {ScatterMode::MAX, {3, 7, 3, 3}}, {ScatterMode::MIN, {3, 3, 3, 2}}};

    for (dtype type : {dtype::Int64, dtype::UInt64}) for (auto& [mode, want] : modes) @autoreleasepool {
        const std::string name = "dtype " + std::to_string((int)type) + " mode " + std::to_string((int)mode);
        auto make = [&] { return matrix::scatter(matrix::full({4}, 3, type), matrix::of<int>({1, 3}), matrix::of<int>({7, 2}).astype(type), 0, mode); };

        matrix r = make();
        check(name + ": throws", metal_throws(r));
        check(name + ": no command buffer left open", !GlobalGPUManager._thread_gCommandBuffer);
        r.eval_cpu();
        check(name + ": eval_cpu after the throw", equals(r, want));

        // An op that Metal finished before the throw keeps its result.
        matrix ones = matrix::full({64}, 1, dtype::Float), two = ones + ones, s = make();
        matrix both = two.slice({R(0, 4)}) + s.astype(dtype::Float);
        check(name + ": throws inside a larger graph", metal_throws(both));
        check(name + ": nothing left open by the larger graph", !GlobalGPUManager._thread_gCommandBuffer);
        both.eval_cpu();
        std::vector<int> plus_two = want;
        for (int& v : plus_two) v += 2;
        check(name + ": larger graph on the CPU after the throw", equals(both, plus_two));
    }

    // Whatever was encoded before the throw must not run later, into memory freed since.
    const size_t n = 1 << 20;
    void* freed = nullptr;
    @autoreleasepool {
        matrix r = matrix::scatter(matrix::full({(size_m)n}, 5, dtype::Int64), matrix::of<int>({1}), matrix::full({1}, 7, dtype::Int64), 0);
        metal_throws(r);
        freed = r.buffer;
    }
    std::vector<void*> blocks;
    while (blocks.size() < 64 && (blocks.empty() || blocks.back() != freed)) blocks.push_back(calloc(n, 8));
    matrix unrelated = matrix::full({1000}, 1, dtype::Float) + 1;
    unrelated.eval_metal();
    size_t overwritten = 0;
    for (void* b : blocks) {
        for (size_t i = 0; i < n; i++) overwritten += ((long long*)b)[i] != 0;
        free(b);
    }
    check("freed memory overwritten (" + std::to_string(overwritten) + " values)", !overwritten);

    if (failures) { printf("%d failed\n", failures); return 1; }
    puts("scatter: 64-bit values throw cleanly on Metal and run on the CPU");
} return 0; }
