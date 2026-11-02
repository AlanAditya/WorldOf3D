#pragma once
// LEGACY: kept as kitti_replay_matrix's pipeline. New code uses drishti (AI/drishti.cpp), the same
// stages as separate functions with matrices in and out.
//
// The SemanticKITTI LiDAR pipeline (kitti_replay's, PS 26053) on matrix: one scan's points in;
// per-point classes, the foveated 2.5D grid and tracked boxes out. Every step is a matrix op (the
// grid's two kernels are gpu_func host_ops, AI/FoveatedGrid.metal). MLX only runs
// SalsaNext: the range image is copied in and the probabilities are copied out.
//
//   points [N, 4] -> project -> image [1, H, W, 5] -> infer (SalsaNext) -> probs [1, H, W, C]
//                 -> label   -> cls, group, owns [N]
//                 -> grid    -> cells [G, 5]
//                 -> detect  -> Detector::boxes [B, BoxCols], tracked across scans
//
// Ground truth goes through the same grid and detect: load_classes reads a scan's labels as
// classes, groups() gives their groups, and truth_scores() the detectors' input.
//
// The graph is rebuilt for every scan at that scan's N, as MLX does. project, label and grid only
// build their part of the graph. infer and detect evaluate what they read on the host, and step()
// evaluates the rest. Pixel index P = H * W means "no pixel" (a point at the origin): the targets
// it scatters into have a spare slot P.
//
// Plain C++ on the matrix API (no Objective-C, no Metal calls). Include it from the one file that
// uses it; it isn't compiled on its own. macOS only (MLX).
//
//   kitti::Sequence seq(dir);
//   kitti::Pipeline pipe(std::make_shared<ai::SalsaNext>(model_path));
//   for (size_t f = 0; f < seq.size(); ++f) {
//       kitti::Frame frame = pipe.step(kitti::Pipeline::load(seq, f), seq.pose(f), f * 0.1);
//       // frame.cls, frame.cells, pipe.detectors[d].boxes ...
//   }

#include <TargetConditionals.h>
#if !TARGET_OS_IPHONE

#include "../matrix/matrix.h"
#include "BoundingBoxes.h"
#include "FoveatedGrid.h"
#include "Kitti.h"
#include "SalsaNext.h"
#include "Tracking.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kitti {

namespace mx = mlx::core;

// The columns of Detector::boxes, one box per row (Float).
enum BoxCol { BoxCX, BoxCY, BoxCZ, BoxLength, BoxWidth, BoxHeight, BoxYaw, BoxPoints, BoxScore,
              BoxTrack,      // the track's id (track::Track::id), stable across scans
              BoxSpeed,      // m/s in the world frame; NaN until the track has a velocity
              BoxCols };

// One class to box and track (bbox::fit_boxes on the points of that class that own their pixel).
struct Detector {
    std::string name;
    int cls;                  // SalsaNext class (1 car, 6 person ...)
    bbox::Params params;
    track::Tracker tracker;
    matrix boxes;             // the last scan's: [B, BoxCols] Float
    bool enabled = true;      // false: detect() skips it and leaves its boxes and tracks as they are
};

// kitti_replay's two: cars on bbox::Params' defaults; people with a finer cell, fewer points and no
// minimum width (a person is about as thin as the slivers the default drops).
inline std::vector<Detector> default_detectors() {
    bbox::Params person;
    person.cell = 0.2f;
    person.min_points = 8;
    person.min_width = 0.0f;
    return {{"car", 1, bbox::Params{}, track::Tracker(), matrix(), true}, {"person", 6, person, track::Tracker(), matrix(), true}};
}

// One scan through the pipeline.
struct Frame {
    size_m n = 0;          // points
    matrix points;         // [N, 4] Float: x, y, z, remission (contiguous)
    matrix pixel;          // [N] Int32: row * W + col, P without a direction
    matrix owner;          // [P] Int32: the point each pixel shows (the closest), INT32_MAX = empty
    matrix image;          // [1, H, W, 5] Float: SalsaNext's normalised input (range, x, y, z, remission)
    matrix probs;          // [1, H, W, C] Float: class probabilities
    matrix cls;            // [N] Int32: class per point (its pixel's argmax; 0 without a pixel)
    matrix group;          // [N] Int32: kitti::Group per point
    matrix owns;           // [N]: nonzero = the point is the one its pixel shows
    matrix cells;          // [G, 5] Float: zmin, zmax, count, group, class per cell of `layout`
    matrix xyz;            // [N, 3] Float: x, y, z, contiguous (for bbox::fit_boxes)
};

class Pipeline {
public:
    std::shared_ptr<ai::SalsaNext> net;
    foveated::Grid layout;                  // the grid's rings: cells[i] is at layout.cell_bounds(i)
    std::vector<Detector> detectors;
    int H, W;
    size_m P;                               // pixels

    explicit Pipeline(std::shared_ptr<ai::SalsaNext> network,
                      const std::vector<foveated::RingSpec>& rings = foveated::default_rings(),
                      std::vector<Detector> dets = default_detectors())
        : net(std::move(network)), layout(rings), detectors(std::move(dets)),
          H(net->height), W(net->width), P((size_m)net->height * net->width) {
        group_table = matrix::withShape({(size_m)net->classes}, dtype::Int32);
        group_table.begin_refcount();
        for (int c = 0; c < net->classes; ++c) ((int32_t*)group_table.buffer)[c] = (int32_t)group_of(c);
        const auto& r = layout.rings();
        rings_f = matrix::withShape({(size_m)r.size(), 2}, dtype::Float);
        rings_i = matrix::withShape({(size_m)r.size(), 3}, dtype::Int32);
        rings_f.begin_refcount();
        rings_i.begin_refcount();
        for (size_t k = 0; k < r.size(); ++k) {
            ((float*)rings_f.buffer)[k * 2] = r[k].cell;
            ((float*)rings_f.buffer)[k * 2 + 1] = r[k].half;
            ((int32_t*)rings_i.buffer)[k * 3] = r[k].n;
            ((int32_t*)rings_i.buffer)[k * 3 + 1] = r[k].band;
            ((int32_t*)rings_i.buffer)[k * 3 + 2] = (int32_t)r[k].offset;
        }
    }

    // Scan `index` of `seq` (its .bin file) straight into an [N, 4] matrix.
    static matrix load(const Sequence& seq, size_t index) {
        const std::string path = seq.path("velodyne", index, ".bin");
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("kitti::Pipeline: can't open " + path);
        std::fseek(fp, 0, SEEK_END);
        const size_m n = (size_m)(std::ftell(fp) / 16);
        std::fseek(fp, 0, SEEK_SET);
        if (n == 0) { std::fclose(fp); throw std::runtime_error("kitti::Pipeline: empty scan " + path); }
        matrix pts = matrix::withShape({n, 4}, dtype::Float);
        pts.begin_refcount();
        const size_t read = std::fread(pts.buffer, 16, n, fp);
        std::fclose(fp);
        if (read != n) throw std::runtime_error("kitti::Pipeline: truncated scan " + path);
        return pts;
    }

    // Scan `index`'s ground truth (its .label file) as SalsaNext's classes (to_train_class): [N] Int32.
    static matrix load_classes(const Sequence& seq, size_t index) {
        const std::string path = seq.path("labels", index, ".label");
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("kitti::Pipeline: can't open " + path);
        std::fseek(fp, 0, SEEK_END);
        const size_m n = (size_m)(std::ftell(fp) / 4);
        std::fseek(fp, 0, SEEK_SET);
        if (n == 0) { std::fclose(fp); throw std::runtime_error("kitti::Pipeline: empty labels " + path); }
        matrix cls = matrix::withShape({n}, dtype::Int32);
        cls.begin_refcount();
        const size_t read = std::fread(cls.buffer, 4, n, fp);
        std::fclose(fp);
        if (read != n) throw std::runtime_error("kitti::Pipeline: truncated labels " + path);
        int32_t* c = (int32_t*)cls.buffer;
        for (size_m i = 0; i < n; ++i) c[i] = to_train_class((uint16_t)((uint32_t)c[i] & 0xFFFF));
        return cls;
    }

    // The whole pipeline on one scan. `pose` maps the scan into the world frame (Sequence::pose),
    // `t` is its time in seconds; both are only used for tracking.
    Frame step(const matrix& points, simd_float4x4 pose, double t) {
        Frame f;
        f.points = points;
        f.n = f.points.shape()[0];
        project(f);
        infer(f);
        label(f);
        grid(f);
        matrix::eval(f.cells);
        detect(f, pose, t);
        matrix::eval(f.cls, f.group, f.owns);   // already run with cells and detect: syncs the handles
        return f;
    }

    // points -> the pixel each point lands in -> the closest point per pixel -> SalsaNext's input,
    // as SalsaNext's own projection builds it (ai::project). Lazy.
    void project(Frame& f) {
        const size_m N = f.n;
        // x, y, z are [N, 1] column views of points: the elementwise ops read them strided.
        matrix xyz = f.points[R(), R(0, 3)];
        matrix x = f.points[R(), R(0, 1)], y = f.points[R(), R(1, 2)], z = f.points[R(), R(2, 3)];
        const float fov_up = net->fov_up / 180.0f * (float)M_PI, fov_down = net->fov_down / 180.0f * (float)M_PI;
        const float fov = std::fabs(fov_down) + std::fabs(fov_up);
        matrix d = matrix::sqrt((xyz * xyz).sum(-1, true));                                   // [N, 1]
        matrix yaw = matrix::arctan2(y, x) * -1.0f;
        matrix pitch = matrix::arcsin(z / d);
        matrix col = matrix::floor((yaw / (float)M_PI + 1.0f) * 0.5f * (float)W).clamp(0, W - 1).astype(dtype::Int32);
        matrix row = matrix::floor((1.0f - (pitch + std::fabs(fov_down)) / fov) * (float)H).clamp(0, H - 1).astype(dtype::Int32);
        f.pixel = matrix::where(d > 0.0f, row * W + col, (int)P).flatten();                  // [N]

        matrix mean = matrix::of<float>({net->means[0], net->means[1], net->means[2], net->means[3], net->means[4]});
        matrix stdv = matrix::of<float>({net->stds[0], net->stds[1], net->stds[2], net->stds[3], net->stds[4]});
        matrix featn = (matrix::concat({d, f.points}, -1) - mean) / stdv;                     // [N, 5]

        // Closest point per pixel, the lowest index on a tie: the smallest distance per pixel, then
        // the smallest index among the points at that distance.
        matrix dn = d.flatten();
        matrix best = matrix::scatter(matrix::full({P + 1}, INFINITY, dtype::Float), f.pixel, dn, 0, ScatterMode::MIN);
        matrix ids = matrix::arange(0, N, 1, dtype::Int32);
        matrix winner_pix = matrix::where(matrix::equal(dn, best.take(f.pixel, 0)), f.pixel, (int)P);
        matrix owner_all = matrix::scatter(matrix::full({P + 1}, INT32_MAX, dtype::Int32), winner_pix, ids, 0, ScatterMode::MIN);
        f.owner = owner_all[R(0, P)];
        f.xyz = xyz.astype(dtype::Float, true);

        // Each pixel shows its owner's features; 0 where no point landed, and for point 0 too, as
        // SalsaNext's mask (proj_idx > 0) does.
        matrix has = matrix::logical_and(f.owner > 0, f.owner < INT32_MAX);
        f.image = matrix::where(has.reshape((int)P, 1), featn.take(f.owner.clamp(0, N - 1), 0), 0.0f).reshape(1, H, W, 5);
    }

    // SalsaNext on the image: evaluates it, copies it into MLX and the probabilities back out.
    void infer(Frame& f) {
        matrix::eval(f.image);
        mx::array in((const float*)f.image.buffer, {1, H, W, 5}, mx::float32);
        mx::array p = (*net)(in);
        mx::eval(p);
        const size_m C = (size_m)net->classes;
        f.probs = matrix::withShape({1, (size_m)H, (size_m)W, C}, dtype::Float);
        f.probs.begin_refcount();
        std::memcpy(f.probs.buffer, p.data<float>(), (size_t)P * C * sizeof(float));
    }

    // Class and group per point (each point takes its pixel's argmax, as SalsaNext does without its
    // KNN clean-up), and whether it owns its pixel. Lazy.
    void label(Frame& f) {
        matrix pixcls = f.probs.argmax(-1).flatten();                                         // [P]
        f.cls = matrix::concat({pixcls, matrix::full({1}, 0, dtype::Int32)}, 0).take(f.pixel, 0);
        f.group = groups(f.cls);
        matrix owner_pad = matrix::concat({f.owner, matrix::full({1}, INT32_MAX, dtype::Int32)}, 0);
        f.owns = matrix::equal(owner_pad.take(f.pixel, 0), matrix::arange(0, f.n, 1, dtype::Int32));
    }

    // The foveated 2.5D grid (foveated::Grid::insert): per point its cell and its values encoded
    // for uint32 atomic MAX, four scatters for the per-cell reductions, then per cell the decoded
    // zmin, zmax, count, group and class. Lazy.
    void grid(Frame& f) {
        const size_m N = f.n, G = (size_m)layout.cell_count();
        matrix enc = matrix::host_op({4, N}, dtype::UInt32, gpu_func("foveated_grid_points", {N}),
                                     {f.points, f.group, rings_f, rings_i});
        auto row_of = [&](int r) { return enc[R(r, r + 1)].flatten(); };
        auto target = [&] { return matrix::full({G + 1}, 0, dtype::UInt32); };              // slot G: outside the grid
        matrix k = row_of(0);
        matrix zmax_key = matrix::scatter(target(), k, row_of(1), 0, ScatterMode::MAX);
        matrix zmin_key = matrix::scatter(target(), k, row_of(2), 0, ScatterMode::MAX);
        matrix counts = matrix::scatter(target(), k, matrix::full({N}, 1, dtype::UInt32), 0, ScatterMode::ADD);
        matrix gkey = matrix::scatter(target(), k, row_of(3), 0, ScatterMode::MAX);
        f.cells = matrix::host_op({G, 5}, dtype::Float, gpu_func("foveated_grid_cells", {G}),
                                  {zmax_key, zmin_key, counts, gkey, f.cls});
    }

    // kitti::Group per point of [N] Int32 classes (the prediction's or load_classes'). Lazy.
    matrix groups(const matrix& cls) { return group_table.take(cls, 0); }

    // detect's input from the prediction: per detector a row, the point's probability of that class
    // where it has that class and owns its pixel (the rest only inherit a closer point's class), -1
    // elsewhere. [D, N] Float. Lazy.
    matrix scores(Frame& f) {
        matrix per_pixel = f.probs.reshape((int)P, net->classes);
        std::vector<matrix> rows;
        for (const Detector& d : detectors) {
            matrix column = per_pixel[R(), R(d.cls, d.cls + 1)].flatten();
            matrix prob = matrix::concat({column, matrix::full({1}, 0.0f, dtype::Float)}, 0).take(f.pixel, 0);
            matrix keep = matrix::logical_and(matrix::equal(f.cls, matrix::scalar(d.cls, dtype::Int32)), f.owns);
            rows.push_back(matrix::where(keep, prob, -1.0f));
        }
        return matrix::stack(rows, 0);
    }

    // detect's input from given classes (ground truth): 1 on every point of the detector's class, -1
    // elsewhere. [D, N] Float. Lazy.
    matrix truth_scores(const matrix& cls) {
        std::vector<matrix> rows;
        for (const Detector& d : detectors)
            rows.push_back(matrix::where(matrix::equal(cls, matrix::scalar(d.cls, dtype::Int32)),
                                         matrix::scalar(1.0f, dtype::Float), -1.0f));
        return matrix::stack(rows, 0);
    }

    // Boxes per detector from the prediction (scores(f)), then tracked in the world frame.
    void detect(Frame& f, simd_float4x4 pose, double t) { if (!detectors.empty()) detect(f, scores(f), pose, t); }

    // Boxes per enabled detector from its row of `scores` ([D, N]: the points with a score >= 0,
    // dropped below params.min_score of their mean score), then tracked in the world frame. Fills
    // each enabled Detector::boxes.
    void detect(Frame& f, matrix scores, simd_float4x4 pose, double t) {
        const size_m D = (size_m)detectors.size();
        matrix::eval(scores, f.xyz);

        const float* p3 = (const float*)f.xyz.buffer;
        for (size_m k = 0; k < D; ++k) {
            Detector& d = detectors[k];
            if (!d.enabled) continue;
            const float* s = (const float*)scores.buffer + (size_t)k * f.n;
            std::vector<bbox::Box> boxes = bbox::fit_boxes(p3, f.n, [&](size_t i) { return s[i] >= 0.0f; }, s, d.params);
            std::vector<float> world;
            for (const bbox::Box& b : boxes) {
                simd_float4 w = simd_mul(pose, simd_make_float4(b.cx, b.cy, b.cz, 1));
                world.push_back(w.x);
                world.push_back(w.y);
            }
            std::vector<int> tids = d.tracker.update(world, t);
            d.boxes = matrix::withShape({(size_m)boxes.size(), BoxCols}, dtype::Float);
            if (boxes.empty()) continue;
            d.boxes.begin_refcount();
            for (size_t j = 0; j < boxes.size(); ++j) {
                const bbox::Box& b = boxes[j];
                const track::Track& tr = d.tracker.tracks()[tids[j]];
                float* o = (float*)d.boxes.buffer + j * BoxCols;
                o[BoxCX] = b.cx; o[BoxCY] = b.cy; o[BoxCZ] = b.cz;
                o[BoxLength] = b.length; o[BoxWidth] = b.width; o[BoxHeight] = b.height; o[BoxYaw] = b.yaw;
                o[BoxPoints] = (float)b.points; o[BoxScore] = b.score;
                o[BoxTrack] = (float)tr.id;
                o[BoxSpeed] = tr.has_velocity ? tr.speed() : NAN;
            }
        }
    }

    // Forget every track (e.g. after seeking: tracking only works over consecutive scans).
    void reset_tracks() { for (Detector& d : detectors) d.tracker.reset(); }

private:
    matrix group_table;                     // [C] Int32: class -> kitti::Group
    matrix rings_f, rings_i;                // the rings for foveated_grid_points: [R, 2] Float, [R, 3] Int32
};

} // namespace kitti

#endif // !TARGET_OS_IPHONE
