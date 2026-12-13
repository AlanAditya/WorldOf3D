// Network analyzer (CoreWLAN, macOS only). The project: the Wi-Fi reads, the scans and the viewers
// that plot them. The `network_analyzer` applet in MatrixH.mm is its main(): it puts the viewers on
// screen, adds the controls and runs the loop.
//
//   history:   the connected network's signal (RSSI) and noise floor over the last minute
//   tiles[i]:  one channel map per band (2.4 / 5 / 6 GHz); every network from the latest scan is a
//              trapezoid across the channels it occupies, as tall as its signal; the connected
//              network is drawn thicker, in white
//   room:      the position map. Two hotspots sit in the room's corners; each one's signal gives a
//              distance (log-distance path loss), each distance a circle around its hotspot, and
//              where the circles cross is where the Mac is. Two anchors leave two answers mirrored
//              across the line between them: both are drawn (A and B).
//   PositionCloud: the same position in 3D, as point clouds (the network_position_point_cloud
//              applet): the anchors, a shell at each one's distance, and a likelihood cloud over the
//              room peaking where they agree.
//
// Included by MatrixH.mm. It includes what it uses (in MatrixH.mm's order: the SOPs expect Camera3D
// and CPURasteriser first), and everything in it is inline, so Xcode also compiling it on its own
// (the folder is synchronized) is harmless.
// Everything here runs on the main thread except scan(), which blocks while the radio hops channels
// and runs on its own queue; its result is a plain vector handed back to main.
//
// SSIDs/BSSIDs are location data since macOS 14: request_location() asks for Location Services
// (needs NSLocationWhenInUseUsageDescription in the Info.plist). Without it names are empty and
// the rest still works.
#pragma once
#include <TargetConditionals.h>
#if !TARGET_OS_IPHONE
#import <CoreWLAN/CoreWLAN.h>
#import <CoreLocation/CoreLocation.h>
#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <unordered_map>
#include "../matrix/matrix.h"
@import Camera3D;
#include "../cpu_rasteriser.hpp"
#include "../SOPs/Viewer.cpp"
#include "../SOPs/Controllers.cpp"
#include "../SOPs/GraphViewer.cpp"
#include "../SOPs/PlotterViewer.h"   // apply_colormap
#include <deque>
#include <string>
#include <vector>
#include "matrix/matrix.h"


namespace netan {

constexpr double kHistorySeconds = 60.0;
constexpr float kFloor = -100.0f;   // dBm at the bottom of every plot
constexpr float kTop = -20.0f;

struct Network {
    std::string ssid, bssid;
    int rssi, noise, channel;
    CWChannelBand band;
    CWChannelWidth width;
};

struct Band {
    CWChannelBand band;
    const char* name;
    float cmin, cmax;   // channel-number range shown
};

inline const Band kBands[] = {
    {kCWChannelBand2GHz, "2.4 GHZ", -1.0f, 16.0f},
    {kCWChannelBand5GHz, "5 GHZ", 30.0f, 170.0f},
    {kCWChannelBand6GHz, "6 GHZ", -3.0f, 237.0f},
};

// Host-filled [n] Float matrix.
inline matrix vec(const std::vector<float>& data) {
    matrix m = matrix::withShape({(size_m)data.size()}, dtype::Float);
    m.begin_refcount();
    std::copy(data.begin(), data.end(), static_cast<float*>(m.buffer));
    return m;
}

inline std::string str(NSString* s) { return s ? std::string(s.UTF8String) : std::string(); }

inline int width_mhz(CWChannelWidth w) {
    switch (w) {
        case kCWChannelWidth40MHz: return 40;
        case kCWChannelWidth80MHz: return 80;
        case kCWChannelWidth160MHz: return 160;
        default: return 20;
    }
}

// Centre channel of a bonded 5 / 6 GHz channel. CoreWLAN only reports the primary channel; the
// bonded blocks are fixed by the standard (36-48 is one 80 MHz block, centre 42, and so on).
// 2.4 GHz has no fixed blocks: use the primary.
inline float centre_channel(int ch, CWChannelBand band, int mhz) {
    if (mhz <= 20 || band == kCWChannelBand2GHz) return (float)ch;
    int span = mhz / 5;   // channel numbers per block (each number is 5 MHz)
    int base = band == kCWChannelBand6GHz ? 1 : (ch >= 149 ? 149 : 36);
    int start = base + ((ch - base) / span) * span;
    return start + (span - 4) / 2.0f;
}

// The network as a trapezoid: rises from the floor at the block's edges to its RSSI.
inline void trapezoid(const Network& n, std::vector<float>& x, std::vector<float>& y) {
    int mhz = width_mhz(n.width);
    float c = centre_channel(n.channel, n.band, mhz), hw = mhz / 10.0f, slope = 0.8f;
    x = {c - hw, c - hw + slope, c + hw - slope, c + hw};
    y = {kFloor, (float)n.rssi, (float)n.rssi, kFloor};
}

// Stable colour per key.
inline simd_float4 colour_for(const std::string& key) {
    float hue = (std::hash<std::string>{}(key) % 360) / 360.0f;
    auto ch = [&](float o) { return 0.35f + 0.6f * std::fabs(std::fmod(hue * 6.0f + o, 6.0f) - 3.0f) / 3.0f; };
    return {ch(0.0f), ch(2.0f), ch(4.0f), 1.0f};
}

// A graph over `viewport` with its own camera. The frame is `half_height` tall either side of the
// centre and as wide as the viewport's aspect ratio allows (`aspect` = the drawable's width / height).
inline std::shared_ptr<GraphViewer> graph_tile(simd_float4 viewport, float aspect, Bounds2D bounds, float half_height = 0.95f) {
    float half_width = half_height * aspect * viewport.z / viewport.w;
    auto g = std::make_shared<GraphViewer>(bounds, Bounds2D{-half_width, half_width, -half_height, half_height});
    g->auto_fit = false;
    g->viewport = viewport;
    g->camera = std::make_shared<Camera3D>();
    return g;
}

// Blocks for a few seconds: call it off the main thread.
inline std::vector<Network> scan(CWInterface* iface) {
    std::vector<Network> out;
    NSError* err = nil;
    NSSet<CWNetwork*>* nets = [iface scanForNetworksWithName:nil error:&err];
    if (!nets) {
        NSLog(@"network_analyzer: scan failed: %@", err.localizedDescription);
        return out;
    }
    for (CWNetwork* n in nets) {
        out.push_back({str(n.ssid), str(n.bssid), (int)n.rssiValue, (int)n.noiseMeasurement,
                       (int)n.wlanChannel.channelNumber, n.wlanChannel.channelBand, n.wlanChannel.channelWidth});
    }
    std::sort(out.begin(), out.end(), [](const Network& a, const Network& b) { return a.rssi > b.rssi; });
    return out;
}

// The scan as a table in the log, strongest first; "*" marks the access point we're connected to.
inline void log_scan(const std::vector<Network>& nets, const std::string& connected_bssid) {
    NSMutableString* out = [NSMutableString stringWithFormat:@"network_analyzer: %zu networks\n  %-32s %-17s %5s %5s %4s %4s\n",
                            nets.size(), "SSID", "BSSID", "dBm", "noise", "ch", "MHz"];
    for (const Network& n : nets) {
        // %s would read the UTF-8 SSID in the system encoding ("Aditya’s" came out as "Aditya‚Äôs").
        NSString* ssid = n.ssid.empty() ? @"?" : @(n.ssid.c_str());
        [out appendFormat:@"%s %@ %-17s %5d %5d %4d %4d\n", n.bssid == connected_bssid && !n.bssid.empty() ? "*" : " ",
                          [ssid stringByPaddingToLength:32 withString:@" " startingAtIndex:0],
                          n.bssid.empty() ? "?" : n.bssid.c_str(), n.rssi, n.noise, n.channel, width_mhz(n.width)];
    }
    NSLog(@"%@", out);
}

// One band's channel map: a pool of lines (grown as scans find more networks, unused ones hidden)
// and a label over each network's peak.
struct BandTile {
    Band band;
    std::shared_ptr<GraphViewer> graph;
    Bounds2D bounds;
    std::vector<LineController> lines;
    LabelController labels{"ssids"};
    LabelController title{"band"};

    void show(const std::vector<Network>& nets, const std::string& connected_bssid, int connected_channel) {
        std::vector<simd_float3> anchors;
        std::vector<std::string> texts;
        std::vector<simd_float2> labelled;   // graph-space peaks that already carry a label
        size_t used = 0;
        bool marked = false;
        for (const Network& n : nets) {
            if (n.band != band.band) continue;
            std::vector<float> x, y;
            trapezoid(n, x, y);
            // Without Location permission BSSIDs are empty: then the connected network is the
            // strongest one on its channel (nets is sorted by signal).
            bool mine = !connected_bssid.empty() ? n.bssid == connected_bssid : !marked && n.channel == connected_channel;
            marked |= mine;
            std::string key = n.bssid.empty() ? std::to_string(n.channel * 1000 + n.rssi * 7 + (int)used) : n.bssid;
            simd_float4 c = mine ? simd_float4{1, 1, 1, 1} : colour_for(key);
            float w = mine ? 0.007f : 0.003f;
            if (used == lines.size()) lines.push_back(graph->plot(vec(x), vec(y), c, w));
            LineController& line = lines[used++];
            line.line_width = w;
            line.node->material.colors = {c.x, c.y, c.z, c.w};
            line.node->visible = true;
            line.update(vec(x), vec(y));
            // Label a peak only if no stronger network's label is close by (nets is strongest first):
            // overlapping plates were unreadable. The connected network is always labelled.
            simd_float2 peak = {0.5f * (x[1] + x[2]), (float)n.rssi};
            float near_x = 0.12f * (bounds.xmax - bounds.xmin), near_y = 6.0f;   // about one label
            bool crowded = std::any_of(labelled.begin(), labelled.end(), [&](simd_float2 q) {
                return std::fabs(q.x - peak.x) < near_x && std::fabs(q.y - peak.y) < near_y;
            });
            if (mine || !crowded) {
                labelled.push_back(peak);
                anchors.push_back(simd_make_float3(peak.x, peak.y, -0.05f));   // graph space: labels follow the graph
                texts.push_back((n.ssid.empty() ? "" : n.ssid + " ") + std::to_string(n.rssi));
            }
        }
        for (size_t i = used; i < lines.size(); ++i) lines[i].node->visible = false;
        if (anchors.empty()) labels.clear();
        else labels.update(anchors, texts);
    }
};


// --- Position from anchors: two hotspots on the front wall, and the room's BITS access point ---

// [0] front-left corner, [1] front-right (back-right with PositionParams::diagonal), [2] the AP, on the
// ceiling above the midpoint between the two phones. Phones are matched by SSID (they randomise their BSSID); the AP by BSSID (every campus AP
// is called BPGC-NAB), its 5 GHz radio: 2.4 and 5 GHz fade differently, so one anchor is one radio.
constexpr int kAnchors = 3, kAP = 2;
struct AnchorInfo {
    const char* title;        // panel name
    const char* ssid;         // match by name (phones), or
    const char* bssid;        // by radio (the AP)
    const char* short_name;   // on the map (the label atlas is upper case)
    simd_float4 colour;
};
inline const AnchorInfo kAnchorInfo[kAnchors] = {
    {"Phonemeow", "Phonemeow", nullptr, "PHONEMEOW", {0.3f, 0.8f, 1.0f, 1.0f}},
    {"Ye le bhikhari", "Ye le bhikhari", nullptr, "BHIKHARI", {1.0f, 0.6f, 0.2f, 1.0f}},
    {"BITS AP (9b:8e)", nullptr, "70:ea:1a:22:9b:8e", "AP", {0.45f, 1.0f, 0.45f, 1.0f}},
};

// Lower case, curly apostrophes as straight ones: iPhones name hotspots "Name’s iPhone".
inline std::string normalise_ssid(std::string s) {
    for (const char* curly : {"\xE2\x80\x99", "\xE2\x80\x98"})
        for (size_t at; (at = s.find(curly)) != std::string::npos;) s.replace(at, 3, "'");
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

inline bool anchor_matches(const AnchorInfo& a, const std::string& ssid, const std::string& bssid) {
    return a.bssid ? normalise_ssid(bssid) == a.bssid : normalise_ssid(ssid) == normalise_ssid(a.ssid);
}

// Log-distance path loss: rssi = rssi_1m - 10 n log10(d), so d = 10^((rssi_1m - rssi) / (10 n)) metres.
// n is about 2 in free space and 2.5-4 indoors (walls, people, furniture).
inline float distance_from_rssi(float rssi, float rssi_1m, float n) {
    return std::pow(10.0f, (rssi_1m - rssi) / (10.0f * n));
}

// Where the circles (a, ra) and (b, rb) cross: two points mirrored across the line a-b. When they
// don't meet (apart, or one inside the other) both answers are the point on that line halfway
// between the two rims, and `met` is false.
struct Fix {
    simd_float2 p[2];
    bool met;
};
inline Fix intersect(simd_float2 a, simd_float2 b, float ra, float rb) {
    simd_float2 ab = b - a;
    float d = std::max(simd_length(ab), 1e-4f);
    simd_float2 u = ab / d, perp = {-u.y, u.x};
    float x = (ra * ra - rb * rb + d * d) / (2 * d), h2 = ra * ra - x * x;
    if (h2 >= 0) {
        float h = std::sqrt(h2);
        return {{a + u * x + perp * h, a + u * x - perp * h}, true};
    }
    if (ra + rb < d) x = 0.5f * (ra + d - rb);               // apart: between the facing rims
    else if (ra > rb) x = 0.5f * (ra + d + rb);              // b's circle inside a's: beyond b
    else x = 0.5f * (-ra + d - rb);                          // a's circle inside b's: beyond a
    simd_float2 p = a + u * x;
    return {{p, p}, false};
}

// The point whose distances to the anchors best match the measured ones: least squares, each anchor
// weighted by 1 / r^2 (a dB of noise moves a far reading more metres than a near one, so near
// anchors are trusted more). A 5 cm grid over the room plus a metre around it: no starting guess
// needed, and no local minimum to get stuck in. `rms`: the weighted RMS misfit, in metres.
struct Fix3 {
    simd_float2 p;
    float rms;
};
inline Fix3 trilaterate(const simd_float2* at, const float* r, int count, Bounds2D area, float step = 0.05f) {
    Fix3 best{{0, 0}, INFINITY};
    float wsum = 0, w[kAnchors];
    for (int i = 0; i < count; ++i) wsum += w[i] = 1.0f / std::max(r[i] * r[i], 0.25f);
    for (float y = area.ymin; y <= area.ymax; y += step)
        for (float x = area.xmin; x <= area.xmax; x += step) {
            float cost = 0;
            for (int i = 0; i < count; ++i) {
                float e = simd_length(simd_make_float2(x, y) - at[i]) - r[i];
                cost += w[i] * e * e;
            }
            if (cost < best.rms) best = {{x, y}, cost};
        }
    best.rms = std::sqrt(best.rms / wsum);
    return best;
}

struct PositionParams {
    float rssi_1m[kAnchors];   // each anchor's signal 1 m away (they all transmit at different power)
    float n;                   // path-loss exponent
    float width, depth;        // room, metres
    bool diagonal;             // hotspots in diagonally opposite corners (else both on the front wall)
    float smoothing;           // 0: raw readings, towards 1: heavier exponential smoothing
    bool use_ap;               // the AP as a third anchor
    float ap_height;           // how far above the Mac it is (its distances are slant distances)
};

inline void anchor_positions(const PositionParams& p, simd_float2 at[kAnchors]) {
    at[0] = {0, 0};
    at[1] = {p.width, p.diagonal ? p.depth : 0};
    at[2] = 0.5f * (at[0] + at[1]);   // on the floor plan, the AP is midway between the phones
}

// The map: the room (origin at its front-left corner, x across, y into the room), the anchors, a
// distance circle around each, the two-hotspot fixes A / B and, with the AP, the three-anchor fix.
struct RoomMap {
    std::shared_ptr<GraphViewer> graph;
    Bounds2D bounds{0, 1, 0, 1};
    LineController outline, circles[kAnchors];
    PointCloudController anchors{"anchors"}, fixes{"fixes"}, you{"you"};
    LabelController labels{"map labels"};

    void build(simd_float4 viewport, float aspect) {
        graph = graph_tile(viewport, aspect, bounds);
        outline = graph->plot(vec({0, 1}), vec({0, 0}), {0.55f, 0.55f, 0.55f, 1}, 0.003f);
        for (int i = 0; i < kAnchors; ++i) {
            simd_float4 c = kAnchorInfo[i].colour;
            circles[i] = graph->plot(vec({0, 1}), vec({0, 0}), {c.x, c.y, c.z, 0.8f}, 0.0025f);
        }
        anchors.point_size = 22.0f;
        fixes.point_size = 20.0f;
        you.point_size = 34.0f;
        graph->add_child(anchors.node, simd_make_float3(0, 0, -0.02f));
        graph->add_child(fixes.node, simd_make_float3(0, 0, -0.03f));
        graph->add_child(you.node, simd_make_float3(0, 0, -0.04f));
        labels.size = 0.024f;
        graph->add_child(labels.node, simd_make_float3(0, 0, 0));   // anchors in graph space (metres): they pan and zoom with the map
    }

    // Graph bounds around the room with a margin, stretched to the frame's shape so metres are
    // square on screen (circles stay round).
    void fit(float width, float depth) {
        const Bounds2D& w = graph->world;
        float m = 0.2f * std::max(width, depth), sx = width + 2 * m, sy = depth + 2 * m;
        float frame = (w.xmax - w.xmin) / (w.ymax - w.ymin);
        if (sx / sy < frame) sx = sy * frame;
        else sy = sx / frame;
        bounds = {width / 2 - sx / 2, width / 2 + sx / 2, depth / 2 - sy / 2, depth / 2 + sy / 2};
        graph->set_bounds(bounds);
    }

    static matrix points(const std::vector<simd_float2>& p) {
        matrix m = matrix::withShape({(size_m)p.size(), 3}, dtype::Float);
        m.begin_refcount();
        float* f = (float*)m.buffer;
        for (size_t i = 0; i < p.size(); ++i) f[3 * i] = p[i].x, f[3 * i + 1] = p[i].y, f[3 * i + 2] = 0;
        return m;
    }
    static matrix colours(const std::vector<simd_float4>& c) {
        matrix m = matrix::withShape({(size_m)c.size(), 4}, dtype::Float);
        m.begin_refcount();
        std::copy((const float*)c.data(), (const float*)c.data() + 4 * c.size(), (float*)m.buffer);
        return m;
    }

    // dist: floor-plan distances (the AP's already corrected for its height). shown[i]: anchor i is
    // in use; have[i]: and heard (else its circle is hidden). fix3: the three-anchor fix, if any.
    void show(const PositionParams& p, const simd_float2 at[kAnchors], const float rssi[kAnchors], const float dist[kAnchors],
              const bool shown[kAnchors], const bool have[kAnchors], const Fix& fix, const Fix3* fix3) {
        if (bounds.xmax - bounds.xmin < 1e-3f || std::fabs(bounds.xmin + bounds.xmax - p.width) > 1e-3f ||
            std::fabs(bounds.ymin + bounds.ymax - p.depth) > 1e-3f)
            fit(p.width, p.depth);
        outline.update(vec({0, p.width, p.width, 0, 0}), vec({0, 0, p.depth, p.depth, 0}));

        auto here = [](simd_float2 q) { return simd_make_float3(q.x, q.y, -0.05f); };   // graph space
        std::vector<float> lines;   // label heights up from the anchor (stacked labels)
        std::vector<simd_float2> anchor_at;
        std::vector<simd_float4> anchor_colours;
        std::vector<simd_float3> label_at;
        std::vector<std::string> texts;
        for (int i = 0; i < kAnchors; ++i) {
            circles[i].node->visible = shown[i] && have[i];
            if (!shown[i]) continue;
            anchor_at.push_back(at[i]);
            anchor_colours.push_back(kAnchorInfo[i].colour);
            // Name on the circle's centre (the label sits just above its anchor), numbers under it.
            char t[48];
            if (have[i]) std::snprintf(t, sizeof t, "%.0f DBM  %.1f M", rssi[i], dist[i]);
            else std::snprintf(t, sizeof t, "NOT HEARD");
            label_at.push_back(here(at[i]));
            texts.push_back(kAnchorInfo[i].short_name);
            lines.push_back(0);
            label_at.push_back(here(at[i]));
            texts.push_back(t);
            lines.push_back(-1.25f);   // under the centre
            if (!have[i]) continue;
            std::vector<float> cx, cy;
            for (int k = 0; k <= 96; ++k) {
                float a = k * 2.0f * (float)M_PI / 96;
                cx.push_back(at[i].x + dist[i] * std::cos(a));
                cy.push_back(at[i].y + dist[i] * std::sin(a));
            }
            circles[i].update(vec(cx), vec(cy));
        }
        anchors.update(points(anchor_at), colours(anchor_colours));

        // A / B from the two hotspots: white when the circles meet, red when they don't; dimmed
        // once the three-anchor fix takes over.
        if (have[0] && have[1]) {
            simd_float4 c = !fix.met ? simd_float4{1, 0.35f, 0.35f, 1} : fix3 ? simd_float4{0.6f, 0.6f, 0.6f, 1} : simd_float4{1, 1, 1, 1};
            fixes.node->visible = true;
            fixes.update(points({fix.p[0], fix.p[1]}), colours({c, c}));
            for (int k = 0; k < (fix.met ? 2 : 1); ++k) {   // unmet: both answers are the same point
                char t[48];
                std::snprintf(t, sizeof t, "%c (%.1f, %.1f)", fix.met ? "AB"[k] : '?', fix.p[k].x, fix.p[k].y);
                label_at.push_back(here(fix.p[k]));
                texts.push_back(t);
                lines.push_back(0.2f);
            }
        } else {
            fixes.node->visible = false;
        }

        you.node->visible = fix3 != nullptr;
        if (fix3) {
            you.update(points({fix3->p}), colours({simd_float4{0.45f, 1.0f, 0.45f, 1}}));
            char t[48];
            std::snprintf(t, sizeof t, "YOU (%.1f, %.1f) MISFIT %.1f M", fix3->p.x, fix3->p.y, fix3->rms);
            label_at.push_back(here(fix3->p));
            texts.push_back(t);
            lines.push_back(0.3f);
        }
        labels.update(label_at, texts, lines);
    }
};


// --- The position as a 3D point cloud (the network_position_point_cloud applet) ---

// Floor plan (x across, y into the room; metres) -> the viewer (y up, looking down -z): the room
// centred on the origin, its front wall towards the camera, `h` metres above the Mac's plane.
inline simd_float3 to_scene(simd_float2 q, float h, float width, float depth) {
    return simd_make_float3(q.x - 0.5f * width, h, 0.5f * depth - q.y);
}

// Plain [n, 3] / [n, 4] Float matrices for the controllers.
inline matrix cloud_points(const std::vector<simd_float3>& p) {
    matrix m = matrix::withShape({(size_m)p.size(), 3}, dtype::Float);
    m.begin_refcount();
    float* f = (float*)m.buffer;
    for (size_t i = 0; i < p.size(); ++i) f[3 * i] = p[i].x, f[3 * i + 1] = p[i].y, f[3 * i + 2] = p[i].z;
    return m;
}
inline matrix cloud_colours(const std::vector<simd_float4>& c) { return RoomMap::colours(c); }

// `count` points spread evenly over a sphere (a Fibonacci lattice).
inline void sphere_points(simd_float3 centre, float r, int count, std::vector<simd_float3>& out) {
    const float golden = (float)M_PI * (3.0f - std::sqrt(5.0f));
    for (int k = 0; k < count; ++k) {
        float y = 1 - 2 * (k + 0.5f) / count, s = std::sqrt(1 - y * y), a = golden * k;
        out.push_back(centre + r * simd_make_float3(s * std::cos(a), y, s * std::sin(a)));
    }
}

// The scene: the room's outline on the Mac's plane, the anchors (the hotspots on that plane, the AP
// above it), a shell of points at each anchor's measured distance, the three-anchor fix with its
// recent trail, and the likelihood cloud: kGrid x kGrid points over the room, each lifted and
// coloured by how well its distances to the anchors match the measured ones,
// fit = exp(-misfit / 2 spread^2) with trilaterate's weighted misfit, so the peak is where the
// shells cross. The cloud is a matrix graph built once (build()); the anchors, their ranges and
// weights are its leaves, rewritten by show() only when a reading changes. Main thread.
struct PositionCloud {
    static constexpr size_m kGrid = 96;
    static constexpr int kShellPoints = 900, kTrail = 120;

    std::shared_ptr<Viewer> viewer = std::make_shared<Viewer>();
    PointCloudController likelihood{"likelihood"}, shells{"distance shells"}, outline{"room"},
                         anchors{"anchors"}, you{"you"}, trail{"trail"};
    LabelController labels{"labels"};
    matrix anchor_leaf, range_leaf, weight_leaf;   // [K, 3] scene positions, [K] slant ranges (m), [K] weights (sum 1)
    matrix cloud;                                  // [G*G, 7]: xyz + rgba
    std::deque<simd_float2> path;                  // the fix on the floor plan, most recent last

    PositionCloud() {
        likelihood.point_size = 6.0f;
        shells.point_size = 3.0f;
        outline.point_size = 4.0f;
        anchors.point_size = 22.0f;
        you.point_size = 30.0f;
        trail.point_size = 9.0f;
        labels.size = 0.022f;
        for (PointCloudController* c : {&likelihood, &shells, &outline, &anchors, &you, &trail}) viewer->nodes.push_back(c->node);
        viewer->add(labels);
    }

    // The likelihood graph. width / depth: the room (slider leaves), spread: how far a misfit (m)
    // still counts as a match, height: how high a perfect match is lifted.
    void build(const matrix& width, const matrix& depth, const matrix& spread, const matrix& height) {
        anchor_leaf = matrix::leaf({(size_m)kAnchors, 3});
        range_leaf = matrix::leaf({(size_m)kAnchors});
        weight_leaf = matrix::leaf({(size_m)kAnchors});

        auto uv = matrix::meshgrid(matrix::linespace(0.0f, 1.0f, kGrid), matrix::linespace(0.0f, 1.0f, kGrid));
        matrix u = uv.first.flatten(), v = uv.second.flatten();   // [G*G], fractions of the room
        matrix x = (u - 0.5f) * width, z = (0.5f - v) * depth;    // to_scene
        matrix on_plane = matrix::stack({x, x * 0.0f, z}, -1);    // [G*G, 3]
        matrix d = (on_plane.unsqueeze(1) - anchor_leaf.unsqueeze(0)).norm(2);   // [G*G, K]
        matrix e = d - range_leaf;
        matrix misfit = (weight_leaf * e * e).sum(1);              // weighted mean square, m^2
        matrix fit = matrix::exp(misfit * -1.0f / (2.0f * spread * spread));

        // Dark blue (no match) -> purple -> orange -> yellow (the fix). RGBA.
        matrix colormap = {
            {0.05f, 0.08f, 0.25f, 1.0f},
            {0.35f, 0.05f, 0.55f, 1.0f},
            {0.85f, 0.25f, 0.30f, 1.0f},
            {1.0f, 0.65f, 0.10f, 1.0f},
            {1.0f, 1.0f, 0.55f, 1.0f},
        };
        colormap.buildMetalBuffer();
        colormap.begin_refcount();
        cloud = matrix::concat({matrix::stack({x, fit * height, z}, -1), apply_colormap(fit, colormap)}, 1);
    }

    // Writes the anchors into the leaves (marked changed only if a value moved) and redraws
    // everything but the likelihood cloud. Returns whether any anchor is in use (else the cloud
    // means nothing and is hidden). Run the graph pass on `cloud` after it, then publish().
    bool show(const PositionParams& p, const float dist[kAnchors], const bool shown[kAnchors], const bool have[kAnchors],
              const Fix3* fix3, bool show_shells, bool show_trail) {
        simd_float2 at[kAnchors];
        anchor_positions(p, at);
        float pos[3 * kAnchors], range[kAnchors], weight[kAnchors], wsum = 0;
        simd_float3 at3[kAnchors];
        for (int i = 0; i < kAnchors; ++i) {
            // The AP is on the ceiling: its range is the slant distance (dist is its floor-plan leg).
            float h = i == kAP ? p.ap_height : 0;
            at3[i] = to_scene(at[i], h, p.width, p.depth);
            pos[3 * i] = at3[i].x, pos[3 * i + 1] = at3[i].y, pos[3 * i + 2] = at3[i].z;
            range[i] = std::sqrt(dist[i] * dist[i] + h * h);
            // As trilaterate: 1 / r^2, near anchors are trusted more.
            weight[i] = shown[i] && have[i] ? 1.0f / std::max(range[i] * range[i], 0.25f) : 0;
            wsum += weight[i];
        }
        for (float& w : weight) w = wsum > 0 ? w / wsum : 0;
        auto write = [](matrix& leaf, const float* values, size_t n) {
            if (std::equal(values, values + n, (const float*)leaf.buffer)) return;
            std::copy(values, values + n, (float*)leaf.buffer);
            leaf.mark_changed();
        };
        write(anchor_leaf, pos, 3 * kAnchors);
        write(range_leaf, range, kAnchors);
        write(weight_leaf, weight, kAnchors);
        likelihood.node->visible = wsum > 0;

        // The room's outline, a dot every 5 cm.
        std::vector<simd_float3> edge;
        const simd_float2 corner[5] = {{0, 0}, {p.width, 0}, {p.width, p.depth}, {0, p.depth}, {0, 0}};
        for (int s = 0; s < 4; ++s) {
            int steps = std::max(1, (int)(simd_distance(corner[s], corner[s + 1]) / 0.05f));
            for (int k = 0; k < steps; ++k)
                edge.push_back(to_scene(corner[s] + (corner[s + 1] - corner[s]) * ((float)k / steps), 0, p.width, p.depth));
        }
        outline.update(cloud_points(edge), cloud_colours(std::vector<simd_float4>(edge.size(), simd_make_float4(0.55f, 0.55f, 0.55f, 1))));

        // Anchors, their shells (dimmed: the cloud is what to read), and their names.
        std::vector<simd_float3> anchor_at, shell_at, label_at;
        std::vector<simd_float4> anchor_colours, shell_colours;
        std::vector<std::string> texts;
        for (int i = 0; i < kAnchors; ++i) {
            if (!shown[i]) continue;
            simd_float4 c = kAnchorInfo[i].colour;
            anchor_at.push_back(at3[i]);
            anchor_colours.push_back(c);
            char t[48];
            if (have[i]) std::snprintf(t, sizeof t, "%s %.1f M", kAnchorInfo[i].short_name, range[i]);
            else std::snprintf(t, sizeof t, "%s NOT HEARD", kAnchorInfo[i].short_name);
            label_at.push_back(at3[i]);
            texts.push_back(t);
            if (!have[i] || !show_shells) continue;
            sphere_points(at3[i], range[i], kShellPoints, shell_at);
            shell_colours.resize(shell_at.size(), simd_make_float4(0.45f * c.xyz, 1));
        }
        anchors.update(cloud_points(anchor_at), cloud_colours(anchor_colours));
        shells.node->visible = !shell_at.empty();
        if (!shell_at.empty()) shells.update(cloud_points(shell_at), cloud_colours(shell_colours));

        // The fix and where it has been (older = dimmer).
        you.node->visible = fix3 != nullptr;
        if (fix3) {
            simd_float3 q = to_scene(fix3->p, 0, p.width, p.depth);
            you.update(cloud_points({q}), cloud_colours({simd_float4{0.45f, 1.0f, 0.45f, 1}}));
            char t[48];
            std::snprintf(t, sizeof t, "YOU (%.1f, %.1f) MISFIT %.1f M", fix3->p.x, fix3->p.y, fix3->rms);
            label_at.push_back(q);
            texts.push_back(t);
            if (path.empty() || simd_distance(path.back(), fix3->p) > 1e-3f) path.push_back(fix3->p);
            while ((int)path.size() > kTrail) path.pop_front();
        }
        trail.node->visible = show_trail && path.size() > 1;
        if (trail.node->visible) {
            std::vector<simd_float3> tp;
            std::vector<simd_float4> tc;
            for (size_t k = 0; k < path.size(); ++k) {
                float age = (float)(k + 1) / path.size();
                tp.push_back(to_scene(path[k], 0.02f, p.width, p.depth));
                tc.push_back(simd_make_float4(0.45f * age, 1.0f * age, 0.45f * age, 1));
            }
            trail.update(cloud_points(tp), cloud_colours(tc));
        }
        labels.update(label_at, texts);
        return wsum > 0;
    }

    // After a pass that recomputed `cloud`: hands the renderer plain copies (the graph rewrites its
    // buffers on the next pass).
    void publish() {
        const size_m n = cloud.shape()[0];
        matrix pts = matrix::withShape({n, 3}, dtype::Float), cols = matrix::withShape({n, 4}, dtype::Float);
        pts.begin_refcount();
        cols.begin_refcount();
        const float* src = (const float*)cloud.buffer;
        float* P = (float*)pts.buffer, * C = (float*)cols.buffer;
        for (size_m i = 0; i < n; ++i) {
            std::copy(src + 7 * i, src + 7 * i + 3, P + 3 * i);
            std::copy(src + 7 * i + 3, src + 7 * i + 7, C + 4 * i);
        }
        likelihood.update(pts, cols);
    }
};

}  // namespace netan

class NetworkAnalyzer {
public:
    struct Sample { double t; float rssi, noise; };

    CWInterface* iface = [CWWiFiClient sharedWiFiClient].interface;   // nil: no Wi-Fi hardware
    CLLocationManager* location = nil;
    std::shared_ptr<GraphViewer> history;
    std::vector<netan::BandTile> tiles;
    LineController rssi_line{"rssi"}, noise_line{"noise"};
    std::deque<Sample> samples;
    std::vector<netan::Network> latest;   // the last scan, strongest first
    // Two full-window pages (one screen held too much to read): the room map, and the signals
    // (history over the two channel maps). show_page() switches.
    enum Page { kRoomMap, kSignals };
    int scan_count = 0;                    // bumped when a scan lands
    bool scanning = false;

    // Position: each anchor's smoothed signal, and the scan it last came from (-1: never heard).
    netan::RoomMap room;
    float anchor_rssi[netan::kAnchors] = {NAN, NAN, NAN};
    int anchor_scan[netan::kAnchors] = {-1, -1, -1};
    struct Position {
        bool have[netan::kAnchors];
        float rssi[netan::kAnchors], dist[netan::kAnchors];   // dist: on the floor plan, metres
        bool live[netan::kAnchors];   // read from the connection 4x a second (else from the last scan)
        netan::Fix fix;               // from the two hotspots: two mirrored answers
        bool have_fix3;               // all three anchors heard (and the AP in use)
        netan::Fix3 fix3;
    };

    // `aspect`: the drawable's width / height, to size the graph frames to their viewports.
    explicit NetworkAnalyzer(float aspect) {
        using namespace netan;
        Bounds2D hb{(float)-kHistorySeconds - 2, 2, kFloor - 5, kTop + 5};
        history = graph_tile(simd_make_float4(0, 0, 1, 0.45f), aspect, hb);
        history->set_bounds(hb);
        // Reference lines at -67 dBm (good enough for calls) and -80 (poor).
        history->plot(vec({(float)-kHistorySeconds, 0}), vec({-67, -67}), {0.25f, 0.45f, 0.25f, 1}, 0.0015f);
        history->plot(vec({(float)-kHistorySeconds, 0}), vec({-80, -80}), {0.5f, 0.25f, 0.2f, 1}, 0.0015f);
        rssi_line = history->plot(vec({-1, 0}), vec({kFloor, kFloor}), {0.3f, 0.8f, 1.0f, 1}, 0.004f);
        noise_line = history->plot(vec({-1, 0}), vec({kFloor, kFloor}), {0.9f, 0.4f, 0.3f, 1}, 0.003f);

        // 2.4 and 5 GHz under the history (the 6 GHz map is left out: nothing around here uses it).
        for (int i = 0; i < 2; ++i) {
            BandTile t{kBands[i]};
            t.bounds = {t.band.cmin, t.band.cmax, kFloor - 5, kTop + 5};
            t.graph = graph_tile(simd_make_float4(i * 0.5f, 0.45f, 0.5f, 0.55f), aspect, t.bounds);
            t.graph->set_bounds(t.bounds);
            t.graph->plot(vec({t.band.cmin, t.band.cmax}), vec({kFloor, kFloor}), {0.3f, 0.3f, 0.3f, 1}, 0.002f);
            t.labels.size = 0.022f;
            t.title.size = 0.045f;
            t.title.update({simd_make_float3(0, t.graph->world.ymax * 0.85f, -0.05f)}, {t.band.name});
            t.graph->add_child(t.labels.node, simd_make_float3(0, 0, 0));
            t.graph->add(t.title);
            tiles.push_back(std::move(t));
        }
        room.build(simd_make_float4(0, 0, 1, 1), aspect);
        show_page(kRoomMap);
    }

    // Main thread (the renderer reads `visible` while drawing).
    void show_page(Page page) {
        room.graph->visible = page == kRoomMap;
        history->visible = page == kSignals;
        for (auto& t : tiles) t.graph->visible = page == kSignals;
    }

    std::vector<std::shared_ptr<Viewer>> viewers() const {
        std::vector<std::shared_ptr<Viewer>> v{history};
        for (const auto& t : tiles) v.push_back(t.graph);
        v.push_back(room.graph);
        return v;
    }

    // Asks for Location Services once (the system shows its prompt; the answer arrives later).
    void request_location() {
        location = [CLLocationManager new];
        if (location.authorizationStatus == kCLAuthorizationStatusNotDetermined)
            [location requestWhenInUseAuthorization];
    }

    std::string location_status() const {
        switch (location ? location.authorizationStatus : kCLAuthorizationStatusNotDetermined) {
            case kCLAuthorizationStatusAuthorizedAlways: return "Allowed";
            case kCLAuthorizationStatusDenied: return "Denied (names hidden)";
            case kCLAuthorizationStatusRestricted: return "Restricted (names hidden)";
            default: return "Not decided (names hidden)";
        }
    }

    // Reads the connected network's signal and noise and redraws the history. Cheap: call it a few
    // times a second.
    Sample poll(double now) {
        samples.push_back({now, (float)iface.rssiValue, (float)iface.noiseMeasurement});
        while (samples.front().t < now - netan::kHistorySeconds) samples.pop_front();
        if (samples.size() >= 2) {
            std::vector<float> x, ry, ny;
            for (const Sample& s : samples) {
                x.push_back((float)(s.t - now));
                ry.push_back(s.rssi);
                ny.push_back(s.noise);
            }
            rssi_line.update(netan::vec(x), netan::vec(ry));
            noise_line.update(netan::vec(x), netan::vec(ny));
        }
        return samples.back();
    }

    // Updates every anchor's signal and redraws the map. Call it from main, a few times a second.
    Position update_position(const netan::PositionParams& p) {
        using namespace netan;
        Position out = measure(p);
        simd_float2 at[kAnchors];
        anchor_positions(p, at);
        bool shown[kAnchors] = {true, true, p.use_ap};
        room.show(p, at, out.rssi, out.dist, shown, out.have, out.fix, out.have_fix3 ? &out.fix3 : nullptr);
        return out;
    }

    // Updates every anchor's signal and works out the position, without drawing. The one the Mac is
    // connected to is read live; the others only change when a scan lands. Main thread.
    Position measure(const netan::PositionParams& p) {
        using namespace netan;
        Position out{};
        std::string connected_ssid = str(iface.ssid), connected_bssid = str(iface.bssid);
        for (int i = 0; i < kAnchors; ++i) {
            const AnchorInfo& a = kAnchorInfo[i];
            float reading = NAN;
            out.live[i] = anchor_matches(a, connected_ssid, connected_bssid);
            if (out.live[i]) {
                reading = (float)iface.rssiValue;
            } else if (anchor_scan[i] != scan_count) {
                for (const Network& n : latest)   // strongest first
                    if (anchor_matches(a, n.ssid, n.bssid)) { reading = (float)n.rssi; break; }
            }
            if (!std::isnan(reading)) {
                // A fresh anchor (or one back after a gap) starts at its reading, not at the old value.
                bool fresh = std::isnan(anchor_rssi[i]) || anchor_scan[i] < scan_count - 3;
                anchor_rssi[i] = fresh ? reading : p.smoothing * anchor_rssi[i] + (1 - p.smoothing) * reading;
                anchor_scan[i] = scan_count;
            }
            // Heard in one of the last three scans (or live).
            out.have[i] = !std::isnan(anchor_rssi[i]) && (out.live[i] || anchor_scan[i] >= scan_count - 3);
            out.rssi[i] = anchor_rssi[i];
            float slant = out.have[i] ? distance_from_rssi(anchor_rssi[i], p.rssi_1m[i], p.n) : 0;
            // The AP is on the ceiling: the floor-plan distance is the slant distance's horizontal
            // leg (0 when the reading says it's closer than its own height: right under it).
            float h = i == kAP ? p.ap_height : 0;
            out.dist[i] = std::sqrt(std::max(slant * slant - h * h, 0.0f));
        }
        simd_float2 at[kAnchors];
        anchor_positions(p, at);
        out.fix = intersect(at[0], at[1], out.dist[0], out.dist[1]);
        out.have_fix3 = p.use_ap && out.have[0] && out.have[1] && out.have[kAP];
        // All three anchors sit on one line (the AP is midway between the phones), so the fix has a
        // mirror image across it, just like A / B. On the front wall the mirror is outside the room:
        // search only the room's side of the wall. (Diagonal: both sides are in the room, and the
        // ambiguity stays.)
        if (out.have_fix3)
            out.fix3 = trilaterate(at, out.dist, kAnchors, {-1, p.width + 1, p.diagonal ? -1.0f : 0.0f, p.depth + 1});
        return out;
    }

    // Scans on `scan_queue`, then shows the result and calls `done` on main. Ignored while a scan
    // is running. Call it from main.
    void start_scan(dispatch_queue_t scan_queue, void (^done)(void)) {
        if (scanning) return;
        scanning = true;
        CWInterface* wifi = iface;
        NetworkAnalyzer* self = this;   // the applet keeps the analyzer alive for the app's lifetime
        dispatch_async(scan_queue, ^{
            std::vector<netan::Network> nets = netan::scan(wifi);
            dispatch_async(dispatch_get_main_queue(), ^{
                self->latest = nets;
                self->scan_count++;
                self->scanning = false;
                std::string mine = netan::str(wifi.bssid);
                int ch = (int)wifi.wlanChannel.channelNumber;
                for (netan::BandTile& t : self->tiles) t.show(self->latest, mine, ch);
                if (done) done();
            });
        });
    }
};
#endif
