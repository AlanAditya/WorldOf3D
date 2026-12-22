// Standalone regression for the compiled-graph JIT (jit_graph_gpu, multi_jit_graph_gpu, and their jit of grad):
// values on CPU and Metal, and a flat heap across repeated calls. Covers view tails (transpose, slice),
// a tail that is the input, tape samples, strided and offset-slice inputs, slices inside the graph,
// nested calls, shared nodes, outputs read by other outputs and dropped siblings in multi-output
// graphs, and gradients through a compiled call; the cases that need a copy throw by default and are run again with stage_io = true. Link against the standalone
// matrix target (.agents/RunningMatrixStandalone.md); pass a case name to run one case. Also run it
// under AddressSanitizer (the heap check is skipped there: ASan's quarantine keeps freed memory in use)
// and with MTL_DEBUG_LAYER=1. See .agents/MemoryManagement.md §8.2-8.3.
#include "matrix.h"
#include <malloc/malloc.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <functional>

static int bad = 0;
static void check(bool ok, const std::string& what) { if (!ok) { bad++; printf("  FAIL %s\n", what.c_str()); } }
static size_t heap() { malloc_statistics_t s; malloc_zone_statistics(nullptr, &s); return s.size_in_use; }

static matrix ramp(int n, float start) {
    matrix m = matrix::arange(start, start + n, 1, dtype::Float);
    m.eval_cpu();
    return m;
}
// body must throw std::invalid_argument.
static void expect_throw(const char* name, const std::function<void()>& body) {
    try { @autoreleasepool { body(); } } catch (const std::invalid_argument& e) { printf("%-40s threw: %s\n", name, e.what()); return; }
    bad++; printf("  FAIL %s did not throw\n", name);
}
static bool near(float a, float b) { return std::fabs(a - b) < 1e-3f * (1 + std::fabs(b)); }
static bool all_near(const matrix& m, const std::function<float(size_t)>& ref) {
    matrix c = matrix::contiguous(m); c.eval_cpu();   // contiguous view of whatever strides m has
    const float* p = (const float*)c.buffer;
    for (size_t i = 0; i < c.total_size; i++) if (!near(p[i], ref(i))) { printf("    [%zu] got %f want %f\n", i, p[i], ref(i)); return false; }
    return true;
}

// Run body `iters` times inside a pool and check the heap after iteration 10. A leak grows it in
// every third of the remaining iterations; a one-off allocation by Metal or the allocator lands in
// one third, so the check uses the smallest.
static void leak_loop(const char* name, int iters, const std::function<void(int)>& body) {
    const int third = (iters - 11) / 3;
    std::vector<long> marks;
    try {
        for (int i = 0; i < iters; i++) {
            @autoreleasepool { body(i); }
            if (i >= 10 && (i - 10) % third == 0 && marks.size() < 4) marks.push_back((long)heap());
        }
    } catch (const std::exception& e) { bad++; printf("  FAIL %s threw: %s\n", name, e.what()); return; }
    long growth[3];
    for (int k = 0; k < 3; k++) growth[k] = marks[k + 1] - marks[k];
    long smallest = std::min({growth[0], growth[1], growth[2]});
#if __has_feature(address_sanitizer)
    smallest = 0;
#endif
    printf("%-40s heap growth by third of %d iters: %ld / %ld / %ld bytes\n", name, 3 * third, growth[0], growth[1], growth[2]);
    check(smallest < 64 * 1024 / 3, std::string(name) + " leaks");
}

int main(int argc, char** argv) { @autoreleasepool {
    std::string only = argc > 1 ? argv[1] : "";
    auto run = [&](const char* n) { return only.empty() || only == n; };
    const int N = 1024;

    if (run("basic")) leak_loop("basic metal", 200, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return matrix::sin(x) * 2.0f + 1.0f; }, matrix::zeros({N}));
        matrix x = ramp(N, i); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { return std::sin(float(i + k)) * 2 + 1; }), "basic metal values");
    });
    if (run("basic_cpu")) leak_loop("basic cpu", 200, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return matrix::sin(x) * 2.0f + 1.0f; }, matrix::zeros({N}));
        matrix x = ramp(N, i); matrix y = fn(x); y.eval_cpu();
        check(all_near(y, [&](size_t k) { return std::sin(float(i + k)) * 2 + 1; }), "basic cpu values");
    });
    if (run("fresh_fn")) leak_loop("jit rebuilt every iter", 100, [&](int i) {
        auto fn = matrix::jit_graph_gpu([](matrix x) { return matrix::sin(x) * 2.0f + 1.0f; }, matrix::zeros({N}));
        matrix x = ramp(N, i); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { return std::sin(float(i + k)) * 2 + 1; }), "fresh fn values");
    });
    if (run("tape_sample")) leak_loop("jit with a tape sample", 100, [&](int i) {
        matrix s = matrix::zeros({N}) + 1.0f;
        auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 3.0f; }, s);
        matrix x = ramp(N, i); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { return 3.0f * (i + k); }), "tape sample values");
    });
    if (run("two_lazy")) leak_loop("two lazy calls summed", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f + 1.0f; }, matrix::zeros({N}));
        matrix a = ramp(N, i), b = ramp(N, 1000 + i);
        matrix z = fn(a) + fn(b); z.eval_metal();
        check(all_near(z, [&](size_t k) { return 2.0f * (i + k) + 1 + 2.0f * (1000 + i + k) + 1; }), "two lazy values");
    });
    if (run("nested")) leak_loop("fn(fn(x))", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f + 1.0f; }, matrix::zeros({N}));
        matrix a = ramp(N, i);
        matrix z = fn(fn(a)); z.eval_metal();
        check(all_near(z, [&](size_t k) { return 2.0f * (2.0f * (i + k) + 1) + 1; }), "nested values");
    });
    if (run("transpose_tail")) leak_loop("transpose tail", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return (x * 2.0f).transpose({1, 0}); }, matrix::zeros({32, 32}));
        matrix x = ramp(N, i).reshape(32, 32); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { size_t r = k / 32, c = k % 32; return 2.0f * (i + c * 32 + r); }), "transpose tail values");
    });
    if (run("slice_tail_strict")) expect_throw("slice tail, strict", [&] {
        matrix::jit_graph_gpu([](matrix x) { return (x * 2.0f).slice(R(100, 900), 0); }, matrix::zeros({N}));
    });
    if (run("slice_tail")) leak_loop("slice tail, staged", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return (x * 2.0f).slice(R(100, 900), 0); }, matrix::zeros({N}), true);
        matrix x = ramp(N, i); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 100 + k); }), "slice tail values");
    });
    if (run("identity_view_strict")) expect_throw("tail is the input (x.T), strict", [&] {
        matrix::jit_graph_gpu([](matrix x) { return x.transpose({1, 0}); }, matrix::zeros({32, 32}));
    });
    if (run("identity_view")) leak_loop("tail is the input (x.T), staged", 20, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x.transpose({1, 0}); }, matrix::zeros({32, 32}), true);
        matrix x = ramp(N, i).reshape(32, 32); matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { size_t r = k / 32, c = k % 32; return float(i + c * 32 + r); }), "identity view values");
    });
    if (run("identity_view_cpu")) leak_loop("tail is the input (x.T) cpu, staged", 20, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x.transpose({1, 0}); }, matrix::zeros({32, 32}), true);
        matrix x = ramp(N, i).reshape(32, 32); matrix y = fn(x); y.eval_cpu();
        check(all_near(y, [&](size_t k) { size_t r = k / 32, c = k % 32; return float(i + c * 32 + r); }), "identity view cpu values");
    });
    if (run("slice_input")) leak_loop("offset-slice inputs, parent dropped", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, matrix::zeros({N}));
        matrix y;
        { matrix big = ramp(2 * N, i); y = fn(big.slice(R(100, 100 + N), 0)); }
        if (i % 2) y.eval_metal(); else y.eval_cpu();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 100 + k); }), "slice input values");
    });
    if (run("slice_sample")) leak_loop("offset-slice sample and inputs", 100, [&](int i) {
        static matrix sample_parent = ramp(2 * N, 0);
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, sample_parent.slice(R(100, 100 + N), 0));
        matrix y;
        { matrix big = ramp(2 * N, i); y = fn(big.slice(R(7, 7 + N), 0)); }
        y.eval_metal();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 7 + k); }), "slice sample values");
    });
    if (run("slice_input_2d")) leak_loop("2D offset slice, strides matching the sample", 100, [&](int i) {
        static matrix sample_parent = matrix::zeros({64, 32}) + 0.0f;
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, sample_parent.slice(R(0, 16), 1));
        matrix y;
        { matrix g = ramp(64 * 32, i).reshape(64, 32); y = fn(g.slice(R(8, 24), 1)); }   // columns 8..23: strides (32, 1)
        if (i % 2) y.eval_metal(); else y.eval_cpu();
        check(all_near(y, [&](size_t k) { size_t r = k / 16, c = k % 16; return 2.0f * (i + r * 32 + 8 + c); }), "2D slice values");
    });
    if (run("slice_reread")) leak_loop("inner slice read twice, slice and plain inputs alternating", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { matrix s = x.slice(R(3, 1000), 0); return s + s; }, matrix::zeros({N}));
        matrix y;
        {
            matrix big = ramp(2 * N, i);
            y = (i % 2) ? fn(big.slice(R(100, 100 + N), 0)) : fn(ramp(N, i + 100));
        }
        y.eval_metal();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 103 + k); }), "slice reread values");
    });
    if (run("slice_input_multi")) leak_loop("multi: offset-slice inputs", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) { return std::vector<matrix>{v[0] * 2.0f, v[1] + 1.0f}; },
                                                     {matrix::zeros({N}), matrix::zeros({N})});
        std::vector<matrix> o;
        { matrix big = ramp(2 * N, i); o = fn({big.slice(R(1, 1 + N), 0), big.slice(R(2, 2 + N), 0)}); }
        o[0].eval_metal(); o[1].eval_metal();
        check(all_near(o[0], [&](size_t k) { return 2.0f * (i + 1 + k); }), "multi slice out0");
        check(all_near(o[1], [&](size_t k) { return float(i + 2 + k) + 1; }), "multi slice out1");
    });
    if (run("inner_slice")) leak_loop("slices inside the graph, inputs dropped", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x.slice(R(3, 1000), 0).slice(R(5, 900), 0) * 2.0f; }, matrix::zeros({N}));
        matrix y;
        { matrix x = ramp(N, i); y = fn(x); }
        y.eval_metal();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 8 + k); }), "inner slice values");
    });
    if (run("inner_slice_multi")) leak_loop("multi: slices inside the graph", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            return std::vector<matrix>{v[0].slice(R(10, 20), 0) + v[1].slice(R(30, 40), 0)};
        }, {matrix::zeros({N}), matrix::zeros({N})});
        matrix y;
        { matrix a = ramp(N, i), b = ramp(N, 2 * i); y = fn({a, b})[0]; }
        y.eval_cpu();
        check(all_near(y, [&](size_t k) { return float(i + 10 + k) + float(2 * i + 30 + k); }), "inner slice multi values");
    });
    if (run("transposed_sample")) leak_loop("transposed input, transposed sample", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, matrix::zeros({32, 32}).transpose({1, 0}));
        matrix x = ramp(N, i).reshape(32, 32).transpose({1, 0});
        matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { size_t r = k / 32, c = k % 32; return 2.0f * (i + c * 32 + r); }), "transposed sample values");
    });
    if (run("transposed_input_strict")) expect_throw("transposed input, contiguous sample, strict", [&] {
        auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, matrix::zeros({32, 32}));
        fn(ramp(N, 0).reshape(32, 32).transpose({1, 0}));
    });
    if (run("transposed_input")) leak_loop("transposed input, contiguous sample, staged", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, matrix::zeros({32, 32}), true);
        matrix x = ramp(N, i).reshape(32, 32).transpose({1, 0});
        matrix y = fn(x); y.eval_metal();
        check(all_near(y, [&](size_t k) { size_t r = k / 32, c = k % 32; return 2.0f * (i + c * 32 + r); }), "transposed input values");
    });
    if (run("wrong_shape")) {
        auto fn = matrix::jit_graph_gpu([](matrix x) { return x * 2.0f; }, matrix::zeros({N}));
        bool threw = false;
        try { matrix x = ramp(N / 2, 0); matrix y = fn(x); y.eval_metal(); } catch (const std::exception& e) { threw = true; printf("wrong shape threw: %s\n", e.what()); }
        check(threw, "smaller input than the sample must throw");
    }
    if (run("multi")) leak_loop("multi jit, shared node", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f + v[1];
            return std::vector<matrix>{s, s * 3.0f};
        }, {matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 5000 + i);
        auto outs = fn({a, b});
        outs[1].eval_metal(); outs[0].eval_metal();
        check(all_near(outs[0], [&](size_t k) { return 2.0f * (i + k) + (5000 + i + k); }), "multi out0");
        check(all_near(outs[1], [&](size_t k) { return 3.0f * (2.0f * (i + k) + (5000 + i + k)); }), "multi out1 (reads out0's node)");
    });
    if (run("multi_consumer_first")) leak_loop("multi: an output read by an earlier one", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f + v[1];
            return std::vector<matrix>{s * 3.0f, s};
        }, {matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 5000 + i);
        auto outs = fn({a, b});
        outs[0].eval_metal();
        check(all_near(outs[0], [&](size_t k) { return 3.0f * (2.0f * (i + k) + (5000 + i + k)); }), "consumer-first out0");
        check(all_near(outs[1], [&](size_t k) { return 2.0f * (i + k) + (5000 + i + k); }), "consumer-first out1");
    });
    if (run("multi_feedback")) {
        // An n-body step fed its own outputs, against the same function run without the JIT.
        const int P = 64;
        auto f = [P](std::vector<matrix> pv) -> std::vector<matrix> {
            matrix p = pv[0];
            matrix v = pv[1];
            matrix dr = p.unsqueeze(0) - p.unsqueeze(1);
            matrix s = (dr * dr).sum(-1, true) + 0.01f;
            matrix a = (dr / (s * matrix::sqrt(s))).sum(1);
            matrix mag = (p * p).sum(-1);
            v = v + a * 0.01f;
            p = p + v * 0.01f;
            matrix c = (mag / mag.mean()).unsqueeze(1);
            return {p, v, matrix::concat({c, c, c, matrix::ones({P, 1})}, -1)};
        };
        matrix p0 = matrix::randn({P, 3}); p0.eval_cpu();
        matrix v0 = matrix::zeros({P, 3}); v0.eval_cpu();
        auto fj = matrix::multi_jit_graph_gpu(f, {p0.ones(), v0.ones()});
        matrix p = matrix::contiguous(p0, true), v = matrix::contiguous(v0, true);
        matrix rp = matrix::contiguous(p0, true), rv = matrix::contiguous(v0, true);
        p.eval_cpu(); v.eval_cpu(); rp.eval_cpu(); rv.eval_cpu();
        p.releaseTape(); v.releaseTape(); rp.releaseTape(); rv.releaseTape();
        for (int frame = 0; frame < 20; frame++) { @autoreleasepool {
            std::vector<matrix> outp = fj({p, v});
            p = outp[0]; v = outp[1]; matrix colour = outp[2];
            p.eval_metal(); v.eval_metal();
            p.releaseTape(); v.releaseTape();
            std::vector<matrix> ref = f({rp, rv});
            for (auto& r : ref) r.eval_cpu();
            rp = ref[0]; rv = ref[1]; rp.releaseTape(); rv.releaseTape();
            auto same = [](const matrix& x, const matrix& y) {
                matrix cx = matrix::contiguous(x), cy = matrix::contiguous(y); cx.eval_cpu(); cy.eval_cpu();
                for (size_t k = 0; k < cx.total_size; k++)
                    if (!near(((float*)cx.buffer)[k], ((float*)cy.buffer)[k])) return false;
                return true;
            };
            check(same(p, rp), "feedback p, frame " + std::to_string(frame));
            check(same(v, rv), "feedback v, frame " + std::to_string(frame));
            check(same(colour, ref[2]), "feedback colour, frame " + std::to_string(frame));
        } }
        printf("multi_feedback done\n");
    }
    if (run("multi_reader_slice")) leak_loop("multi: slice of an output read by another", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f;
            return std::vector<matrix>{s.slice(R(10, 20), 0) + 1.0f, s};
        }, {matrix::zeros({N})});
        matrix y;
        { matrix a = ramp(N, i); auto outs = fn({a}); y = outs[0]; }   // s's output dropped
        y.eval_metal();
        check(all_near(y, [&](size_t k) { return 2.0f * (i + 10 + k) + 1; }), "reader slice values");
    });
    if (run("multi_same_node_strict")) expect_throw("multi: two outputs on one node, strict", [&] {
        matrix::multi_jit_graph_gpu([](std::vector<matrix> v) { matrix s = v[0] * 2.0f; return std::vector<matrix>{s, s}; }, {matrix::zeros({N})});
    });
    if (run("multi_same_node")) leak_loop("multi: two outputs on one node, staged", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) { matrix s = v[0] * 2.0f; return std::vector<matrix>{s, s}; }, {matrix::zeros({N})}, true);
        matrix a = ramp(N, i);
        auto outs = fn({a}); outs[0].eval_metal(); outs[1].eval_metal();
        check(all_near(outs[0], [&](size_t k) { return 2.0f * (i + k); }), "same node out0");
        check(all_near(outs[1], [&](size_t k) { return 2.0f * (i + k); }), "same node out1");
    });
    if (run("multi_cpu")) leak_loop("multi jit cpu", 100, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f + v[1];
            return std::vector<matrix>{s, s * 3.0f};
        }, {matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 5000 + i);
        auto outs = fn({a, b});
        outs[1].eval_cpu(); outs[0].eval_cpu();
        check(all_near(outs[0], [&](size_t k) { return 2.0f * (i + k) + (5000 + i + k); }), "multi cpu out0");
        check(all_near(outs[1], [&](size_t k) { return 3.0f * (2.0f * (i + k) + (5000 + i + k)); }), "multi cpu out1");
    });
    if (run("multi_drop")) leak_loop("multi jit, sibling dropped", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            return std::vector<matrix>{v[0] * 2.0f, v[0] + v[1]};
        }, {matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 5000 + i);
        matrix keep;
        { auto outs = fn({a, b}); keep = outs[1]; }
        keep.eval_metal();
        check(all_near(keep, [&](size_t k) { return float(i + k) + (5000 + i + k); }), "multi dropped sibling values");
    });
    if (run("multi_transpose_tail")) leak_loop("multi jit, transposed tail read by another", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f;
            return std::vector<matrix>{s + v[1], s.transpose({1, 0})};
        }, {matrix::zeros({32, 32}), matrix::zeros({32, 32})});
        matrix a = ramp(N, i).reshape(32, 32), b = ramp(N, 7).reshape(32, 32);
        auto outs = fn({a, b});
        outs[0].eval_metal(); outs[1].eval_metal();
        check(all_near(outs[0], [&](size_t k) { return 2.0f * (i + k) + (7 + k); }), "multi sum");
        check(all_near(outs[1], [&](size_t k) { size_t r = k / 32, c = k % 32; return 2.0f * (i + c * 32 + r); }), "multi transposed tail");
    });
    if (run("multi_tail_view")) leak_loop("multi jit, transposed + slice tails, staged", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) {
            matrix s = v[0] * 2.0f;
            return std::vector<matrix>{s.transpose({1, 0}), (v[1] + 1.0f).slice(R(4, 20), 0)};
        }, {matrix::zeros({32, 32}), matrix::zeros({32, 32})}, true);
        matrix a = ramp(N, i).reshape(32, 32), b = ramp(N, 7).reshape(32, 32);
        auto outs = fn({a, b});
        outs[0].eval_metal(); outs[1].eval_metal();
        check(all_near(outs[0], [&](size_t k) { size_t r = k / 32, c = k % 32; return 2.0f * (i + c * 32 + r); }), "multi transposed tail");
        check(all_near(outs[1], [&](size_t k) { return float(7 + 4 * 32 + k) + 1; }), "multi slice tail");
    });
    if (run("grad")) leak_loop("jit of grad", 100, [&](int i) {
        static auto g = matrix::jit_graph_gpu(matrix::grad([](matrix x) { return matrix::sin(x).sum(); }), matrix::zeros({N}));
        matrix x = ramp(N, i); matrix d = g(x); d.eval_metal();
        check(all_near(d, [&](size_t k) { return std::cos(float(i + k)); }), "grad values");
    });
    if (run("grad_multi")) leak_loop("multi jit of grad", 100, [&](int i) {
        static auto g = matrix::multi_jit_graph_gpu(matrix::grad([](std::vector<matrix> v) { return (v[0] * v[1]).sum(); }),
                                                    std::vector<matrix>{matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 3);
        auto d = g({a, b}); d[0].eval_metal(); d[1].eval_metal();
        check(all_near(d[0], [&](size_t k) { return float(3 + k); }), "grad multi d0");
        check(all_near(d[1], [&](size_t k) { return float(i + k); }), "grad multi d1");
    });
    // Gradients through a compiled call (not a jit of grad): each value is checked against the closed form.
    if (run("grad_through")) leak_loop("grad through a jit", 100, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({N}));
        matrix x = ramp(N, i);
        matrix d = matrix::grad([&](matrix v) { return fn(v).sum(); })(x);
        if (i % 2) d.eval_metal(); else d.eval_cpu();
        check(all_near(d, [&](size_t k) { return 2.0f * (i + k); }), "grad through values");
    });
    if (run("grad_through_chain")) leak_loop("grad of sum(fn(fn(x))^2)", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return matrix::sin(x) * 2.0f; }, matrix::zeros({N}));
        matrix x = ramp(N, i) * 0.01f;
        matrix d = matrix::grad([&](matrix v) { matrix y = fn(fn(v)); return (y * y).sum(); })(x);
        d.eval_metal();
        check(all_near(d, [&](size_t k) { float a = 0.01f * (i + k), b = 2 * std::sin(a);
            return 2 * (2 * std::sin(b)) * 2 * std::cos(b) * 2 * std::cos(a); }), "chain values");
    });
    if (run("grad_through_two_calls")) leak_loop("grad of fn(x) * fn(3x)", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({N}));
        matrix x = ramp(N, i) * 0.01f;
        matrix d = matrix::grad([&](matrix v) { return (fn(v) * fn(v * 3.0f)).sum(); })(x);
        d.eval_metal();
        check(all_near(d, [&](size_t k) { float a = 0.01f * (i + k); return 36 * a * a * a; }), "two calls values");
    });
    if (run("grad_through_multi")) leak_loop("grad through a multi jit, both outputs", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) { return std::vector<matrix>{v[0] * v[1], v[0] + v[1] * v[1]}; },
                                                     {matrix::zeros({N}), matrix::zeros({N})});
        matrix a = ramp(N, i), b = ramp(N, 3);
        auto d = matrix::grad([&](std::vector<matrix> v) { auto o = fn(v); return (o[0] * 2.0f + o[1]).sum(); })({a, b});
        d[0].eval_metal(); d[1].eval_metal();
        check(all_near(d[0], [&](size_t k) { return 2.0f * (3 + k) + 1; }), "multi d0");
        check(all_near(d[1], [&](size_t k) { return 2.0f * (i + k) + 2.0f * (3 + k); }), "multi d1");
    });
    if (run("grad_through_multi_aliased")) leak_loop("grad of fn(x, x) and fn(x, 2x)", 50, [&](int i) {
        static auto fn = matrix::multi_jit_graph_gpu([](std::vector<matrix> v) { return std::vector<matrix>{v[0] * v[0] * v[1]}; },
                                                     {matrix::zeros({N}), matrix::zeros({N})});
        matrix x = ramp(N, i) * 0.01f;
        matrix same = matrix::grad([&](matrix v) { return fn({v, v})[0].sum(); })(x);
        matrix dependent = matrix::grad([&](matrix v) { return fn({v, v * 2.0f})[0].sum(); })(x);
        same.eval_metal(); dependent.eval_metal();
        check(all_near(same, [&](size_t k) { float a = 0.01f * (i + k); return 3 * a * a; }), "fn(x, x) values");
        check(all_near(dependent, [&](size_t k) { float a = 0.01f * (i + k); return 6 * a * a; }), "fn(x, 2x) values");
    });
    if (run("grad_through_second")) leak_loop("second derivative through a jit", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * x * x; }, matrix::zeros({N}));
        matrix x = ramp(N, i);
        matrix d = matrix::laplacian([&](std::vector<matrix> v) { return fn(v[0]).sum(); })({x});
        d.eval_metal();
        check(all_near(d, [&](size_t k) { return 6.0f * (i + k); }), "second derivative values");
    });
    if (run("grad_through_in_jit")) leak_loop("jit of a grad through a jit", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({N}));
        static auto g = matrix::jit_graph_gpu(matrix::grad([](matrix v) { matrix y = fn(v); return (y * y).sum(); }), matrix::zeros({N}));
        matrix x = ramp(N, i) * 0.01f; matrix d = g(x); d.eval_metal();
        check(all_near(d, [&](size_t k) { float a = 0.01f * (i + k); return 4 * a * a * a; }), "jit(grad(jit)) values");
    });
    if (run("grad_through_slice")) leak_loop("grad through a jit of a slice it reassigns", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { x = x * x; return x * 3.0f; }, matrix::zeros({N}));
        matrix big = ramp(2 * N, i);
        matrix d = matrix::grad([&](matrix v) { return fn(v.slice(R(100, 100 + N), 0)).sum(); })(big);
        d.eval_metal();
        check(all_near(d, [&](size_t k) { return k >= 100 && k < size_t(100 + N) ? 6.0f * (i + k) : 0.0f; }), "slice grad values");
        check(all_near(big, [&](size_t k) { return float(i + k); }), "the input is left alone");
    });
    if (run("grad_through_layouts")) leak_loop("grad through a staged jit, transposed in and out", 50, [&](int i) {
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return (x * x).transpose({1, 0}); }, matrix::zeros({32, 32}), true);
        matrix x = ramp(N, i).reshape(32, 32), w = ramp(N, 1).reshape(32, 32);
        matrix d = matrix::grad([&](matrix v) { return (fn(v.transpose({1, 0})) * w).sum(); })(x);
        d.eval_metal();
        check(all_near(d, [&](size_t k) { return 2.0f * (i + k) * (1 + k); }), "layout values");
    });
    if (run("grad_through_shapes")) leak_loop("grad through a jit, 1 element and 6D", 20, [&](int i) {
        static auto one = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({1}));
        static auto six = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({2, 2, 2, 2, 2, 2}));
        matrix a = ramp(1, i), b = ramp(64, i).reshape(std::vector<size_m>{2, 2, 2, 2, 2, 2});
        matrix da = matrix::grad([&](matrix v) { return one(v); })(a), db = matrix::grad([&](matrix v) { return six(v).reshape(64).sum(0); })(b);
        da.eval_metal(); db.eval_metal();
        check(all_near(da, [&](size_t k) { return 2.0f * i; }), "one element values");
        check(all_near(db, [&](size_t k) { return 2.0f * (i + k); }), "6D values");
    });
    // The same matrix passed twice, or one parameter built from another: one partial per parameter.
    if (run("grad_aliased")) leak_loop("grad of f(t, t) and f(t, 2t), no jit", 50, [&](int i) {
        auto f = [](std::vector<matrix> v) { return (v[0] * v[0] * v[1]).sum(); };
        matrix x = ramp(N, i), t = x * 0.01f;
        x.begin_refcount();   // so {x, x} shares one buffer
        auto t_at = [i](size_t k) { return 0.01f * (i + k); };
        auto leaf = matrix::grad(f)({x, x}), same = matrix::grad(f)({t, t}), dep = matrix::grad(f)({t, t * 2.0f});
        for (auto* g : {&leaf, &same, &dep}) for (auto& d : *g) d.eval_metal();
        check(all_near(leaf[0], [&](size_t k) { return 2.0f * (i + k) * (i + k); }) && all_near(leaf[1], [&](size_t k) { return float(i + k) * (i + k); }), "f(x, x), plain x");
        check(all_near(same[0], [&](size_t k) { return 2 * t_at(k) * t_at(k); }) && all_near(same[1], [&](size_t k) { return t_at(k) * t_at(k); }), "f(t, t)");
        check(all_near(dep[0], [&](size_t k) { return 4 * t_at(k) * t_at(k); }) && all_near(dep[1], [&](size_t k) { return t_at(k) * t_at(k); }), "f(t, 2t)");
        // d2/da2 (a a b) + d2/db2 = 2b, with a and b the same matrix
        matrix lap = matrix::laplacian(f)({t, t}); lap.eval_metal();
        check(all_near(lap, [&](size_t k) { return 2 * t_at(k); }), "laplacian f(t, t)");
    });
    if (run("copy_contiguous")) leak_loop("copy and contiguous", 60, [&](int i) {
        matrix x = ramp(N, i).reshape(32, 32); x.eval_cpu();
        matrix c = matrix::copy(x), packed = matrix::contiguous(x), deep = matrix::contiguous(x, true), t = matrix::contiguous(x.T());
        matrix s = matrix::contiguous(x.slice({R(2, 30), R(1, 9)})), again = matrix::contiguous(c, true);
        for (auto* m : {&c, &packed, &deep, &t, &s, &again}) { if (i % 2) m->eval_metal(); else m->eval_cpu(); }
        x.eval_cpu();
        check(c.buffer == x.buffer && c.tape != x.tape, "copy: a new node on the same memory");
        check(packed.buffer == x.buffer && packed.tape == x.tape, "contiguous: a packed input comes back as is");
        check(deep.buffer != x.buffer && again.buffer != x.buffer && t.buffer != x.buffer, "contiguous: copies own their memory");
        check(!(t.flags & NON_CONTIGUOUS_FLAG) && !(s.flags & NON_CONTIGUOUS_FLAG), "contiguous: the copy is packed");
        const float *tp = (float*)t.buffer, *sp = (float*)s.buffer, *dp = (float*)deep.buffer;
        bool ok = true;
        for (int r = 0; r < 32; r++) for (int k = 0; k < 32; k++) ok = ok && tp[r * 32 + k] == i + k * 32 + r && dp[r * 32 + k] == i + r * 32 + k;
        for (int r = 0; r < 28; r++) for (int k = 0; k < 8; k++) ok = ok && sp[r * 8 + k] == i + (r + 2) * 32 + k + 1;
        check(ok, "contiguous values");
        c = c * 0.0f; c.eval_cpu();   // a copied slice or node is a handle: assigning rebinds it
        check(((float*)x.buffer)[5] == i + 5, "assigning to a copy leaves the source alone");
    });
    if (run("nested_tail")) leak_loop("jit whose output is another jit's", 50, [&](int i) {
        static auto in = matrix::jit_graph_gpu([](matrix x) { return x * x; }, matrix::zeros({N}));
        static auto fn = matrix::jit_graph_gpu([](matrix x) { return in(x + 1.0f); }, matrix::zeros({N}));
        matrix a = ramp(N, i), b = ramp(N, 2 * i);
        matrix y = fn(a), z = fn(b); y.eval_metal(); z.eval_metal();
        check(all_near(y, [&](size_t k) { return float(i + k + 1) * (i + k + 1); }), "nested tail values");
        check(all_near(z, [&](size_t k) { return float(2 * i + k + 1) * (2 * i + k + 1); }), "nested tail, second call");
    });
    printf(bad ? "%d FAILURES\n" : "all passed\n", bad);
    return bad != 0;
} }
