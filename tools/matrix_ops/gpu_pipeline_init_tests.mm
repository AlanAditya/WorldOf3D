// Standalone stress test: independent graphs race to initialize each new GPU
// pipeline. Link against the matrix standalone target and run with Metal validation.
#include "matrix.h"
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

int main() { @autoreleasepool {
    constexpr int count = 8;
    std::atomic<int> ready{0}, failures{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < count; ++t) threads.emplace_back([&] { @autoreleasepool {
        try {
            matrix x = matrix::arange(0, 16, 1, dtype::Float).reshape(4, 4).T();
            matrix whole = matrix::floor(x);
            matrix valid = matrix::logical_and(whole > 2.0f, whole < 12.0f);
            matrix selected = matrix::arctan2(matrix::arcsin(x / 32.0f), matrix::scalar(1.0f));
            matrix result = matrix::where(valid, selected, matrix::full({4, 4}, -3.0f));
            ready.fetch_add(1);
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            result.eval_metal();
            const float* got = static_cast<const float*>(result.buffer);
            for (int i = 0; i < 16; ++i) {
                float v = float((i % 4) * 4 + i / 4);
                float expected = v > 2 && v < 12 ? std::atan2(std::asin(v / 32.0f), 1.0f) : -3.0f;
                if (std::abs(got[i] - expected) > 2e-5f) { failures.fetch_add(1); break; }
            }
        } catch (...) {
            failures.fetch_add(1);
            // Ensure the main thread never waits forever if setup itself fails.
            ready.fetch_add(1);
        }
    }});
    while (ready.load(std::memory_order_acquire) < count) std::this_thread::yield();
    start.store(true, std::memory_order_release);
    for (auto& thread : threads) thread.join();
    if (failures.load()) return 1;
    puts("Concurrent per-operation GPU pipeline initialization passed");
} }
