// imgsense - a small image classifier built with plain C++ and stb_image.
// Portable across operating systems and CPU architectures; the model file is
// endian-independent. Build with CMake.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4244 4267 4456 4457 4701 4703 4996)
#endif
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace fs = std::filesystem;

static const int kImgW = 64;
static const int kImgH = 64;
static const char kVersion[] = "V1.0";

namespace fe {
constexpr int HB = 12;      // hue histogram
constexpr int SB = 4;       // saturation histogram
constexpr int VB = 4;       // value histogram
constexpr int HSH = 8;      // hue bins of the joint hue/saturation histogram
constexpr int HSS = 3;      // saturation bins of the joint hue/saturation histogram
constexpr int ORI = 8;      // gradient orientation bins
constexpr int Dim = HB + SB + VB + HSH * HSS + 9 * 6 + 3 + 3 + ORI + 1;
}  // namespace fe

static_assert(fe::Dim == 113, "unexpected feature dimension");
static_assert(sizeof(float) == 4, "the model format expects 32-bit floats");
static_assert(std::numeric_limits<float>::is_iec559, "the model format expects IEEE-754 floats");

// ---------------------------------------------------------------- strings

static fs::path PathFromUtf8(const std::string& s) { return fs::u8path(s); }

static void Out(const std::string& s) {
    if (!s.empty()) std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
}

static std::string Trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) ++b;
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    std::string r = s.substr(b, e - b);
    if (r.size() >= 3 && (unsigned char)r[0] == 0xEF && (unsigned char)r[1] == 0xBB &&
        (unsigned char)r[2] == 0xBF) {
        r.erase(0, 3);
    }
    if (r.size() >= 2 && r.front() == '"' && r.back() == '"') r = r.substr(1, r.size() - 2);
    return r;
}

#if defined(_WIN32)
static std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}
#endif

// Reads one line from the console (Unicode aware) or from redirected stdin (UTF-8).
static bool ReadLine(std::string& out) {
#if defined(_WIN32)
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (in && GetConsoleMode(in, &mode)) {
        wchar_t buf[4096];
        DWORD read = 0;
        if (!ReadConsoleW(in, buf, 4095, &read, nullptr)) return false;
        std::wstring w(buf, (size_t)read);
        while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
        out = WideToUtf8(w);
        return true;
    }
#endif
    std::string line;
    if (!std::getline(std::cin, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    out = line;
    return true;
}

// ---------------------------------------------------------------- image decoding

// Crops to the foreground bounding box (estimated from the border colour) and
// rescales it to 64x64, so objects are compared at a comparable size and position.
static void CropToContent(std::vector<unsigned char>& rgba) {
    const int W = kImgW, H = kImgH;
    double br = 0.0, bg = 0.0, bb = 0.0;
    int n = 0;
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; y += H - 1) {
            const unsigned char* p = &rgba[((size_t)y * W + x) * 4];
            if (p[3] < 8) continue;
            br += p[2];
            bg += p[1];
            bb += p[0];
            ++n;
        }
    }
    for (int y = 1; y < H - 1; ++y) {
        for (int x = 0; x < W; x += W - 1) {
            const unsigned char* p = &rgba[((size_t)y * W + x) * 4];
            if (p[3] < 8) continue;
            br += p[2];
            bg += p[1];
            bb += p[0];
            ++n;
        }
    }
    if (n == 0) return;
    br /= n;
    bg /= n;
    bb /= n;

    int minX = W, minY = H, maxX = -1, maxY = -1;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const unsigned char* p = &rgba[((size_t)y * W + x) * 4];
            if (p[3] < 8) continue;
            double dr = p[2] - br, dg = p[1] - bg, db = p[0] - bb;
            if (dr * dr + dg * dg + db * db < 36.0 * 36.0) continue;
            minX = std::min(minX, x);
            maxX = std::max(maxX, x);
            minY = std::min(minY, y);
            maxY = std::max(maxY, y);
        }
    }
    if (maxX < 0) return;
    int bw = maxX - minX + 1, bh = maxY - minY + 1;
    if (bw < 6 || bh < 6) return;

    double mx = bw * 0.10 + 2.0, my = bh * 0.10 + 2.0;
    double x0 = std::max(0.0, (double)minX - mx);
    double y0 = std::max(0.0, (double)minY - my);
    double x1 = std::min((double)W, (double)(maxX + 1) + mx);
    double y1 = std::min((double)H, (double)(maxY + 1) + my);

    auto sample = [&](int x, int y, int c) -> double {
        x = std::min(W - 1, std::max(0, x));
        y = std::min(H - 1, std::max(0, y));
        return rgba[((size_t)y * W + x) * 4 + c];
    };

    std::vector<unsigned char> dst((size_t)W * H * 4, 255);
    for (int dy = 0; dy < H; ++dy) {
        for (int dx = 0; dx < W; ++dx) {
            double sx = x0 + ((dx + 0.5) / W) * (x1 - x0) - 0.5;
            double sy = y0 + ((dy + 0.5) / H) * (y1 - y0) - 0.5;
            sx = std::min((double)W - 1.0, std::max(0.0, sx));
            sy = std::min((double)H - 1.0, std::max(0.0, sy));
            int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
            double fx = sx - ix, fy = sy - iy;
            for (int c = 0; c < 3; ++c) {
                double v = sample(ix, iy, c) * (1 - fx) * (1 - fy) +
                           sample(ix + 1, iy, c) * fx * (1 - fy) +
                           sample(ix, iy + 1, c) * (1 - fx) * fy +
                           sample(ix + 1, iy + 1, c) * fx * fy;
                dst[((size_t)dy * W + dx) * 4 + c] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
            }
        }
    }
    rgba.swap(dst);
}

// Box filter for downscaling: each destination pixel averages the source area it covers.
static void ResizeArea(const unsigned char* src, int sw, int sh, unsigned char* dst, int dw, int dh) {
    for (int dy = 0; dy < dh; ++dy) {
        const double y0 = (double)sh * dy / dh;
        const double y1 = (double)sh * (dy + 1) / dh;
        const int iy0 = (int)std::floor(y0), iy1 = (int)std::ceil(y1);
        for (int dx = 0; dx < dw; ++dx) {
            const double x0 = (double)sw * dx / dw;
            const double x1 = (double)sw * (dx + 1) / dw;
            const int ix0 = (int)std::floor(x0), ix1 = (int)std::ceil(x1);
            double acc[3] = {0.0, 0.0, 0.0};
            double wsum = 0.0;
            for (int sy = std::max(0, iy0); sy < std::min(sh, iy1); ++sy) {
                double wy = std::min(y1, (double)(sy + 1)) - std::max(y0, (double)sy);
                if (wy <= 0.0) continue;
                for (int sx = std::max(0, ix0); sx < std::min(sw, ix1); ++sx) {
                    double wx = std::min(x1, (double)(sx + 1)) - std::max(x0, (double)sx);
                    if (wx <= 0.0) continue;
                    double w = wx * wy;
                    const unsigned char* p = src + ((size_t)sy * sw + sx) * 4;
                    acc[0] += p[0] * w;
                    acc[1] += p[1] * w;
                    acc[2] += p[2] * w;
                    wsum += w;
                }
            }
            unsigned char* q = dst + ((size_t)dy * dw + dx) * 4;
            if (wsum <= 0.0) {
                int sx = std::min(sw - 1, std::max(0, (int)(x0)));
                int sy = std::min(sh - 1, std::max(0, (int)(y0)));
                const unsigned char* p = src + ((size_t)sy * sw + sx) * 4;
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
            } else {
                for (int c = 0; c < 3; ++c) {
                    double v = acc[c] / wsum;
                    q[c] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : std::lround(v)));
                }
            }
            q[3] = 255;
        }
    }
}

// Bilinear filter for upscaling (also used when one axis would shrink and the other grow).
static void ResizeBilinear(const unsigned char* src, int sw, int sh, unsigned char* dst, int dw, int dh) {
    const double stepX = (double)sw / dw, stepY = (double)sh / dh;
    for (int dy = 0; dy < dh; ++dy) {
        double sy = (dy + 0.5) * stepY - 0.5;
        sy = std::min((double)sh - 1.0, std::max(0.0, sy));
        int iy = (int)std::floor(sy);
        double fy = sy - iy;
        int iy2 = std::min(sh - 1, iy + 1);
        for (int dx = 0; dx < dw; ++dx) {
            double sx = (dx + 0.5) * stepX - 0.5;
            sx = std::min((double)sw - 1.0, std::max(0.0, sx));
            int ix = (int)std::floor(sx);
            double fx = sx - ix;
            int ix2 = std::min(sw - 1, ix + 1);
            const unsigned char* p00 = src + ((size_t)iy * sw + ix) * 4;
            const unsigned char* p10 = src + ((size_t)iy * sw + ix2) * 4;
            const unsigned char* p01 = src + ((size_t)iy2 * sw + ix) * 4;
            const unsigned char* p11 = src + ((size_t)iy2 * sw + ix2) * 4;
            unsigned char* q = dst + ((size_t)dy * dw + dx) * 4;
            for (int c = 0; c < 3; ++c) {
                double v = p00[c] * (1 - fx) * (1 - fy) + p10[c] * fx * (1 - fy) +
                           p01[c] * (1 - fx) * fy + p11[c] * fx * fy;
                q[c] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : std::lround(v)));
            }
            q[3] = 255;
        }
    }
}

// Decodes a PNG/JPEG to a 64x64 BGRA buffer. The image is scaled with its aspect
// ratio preserved and centred on a white canvas, then cropped to its content.
static bool LoadImage(const std::string& path, std::vector<unsigned char>& rgba, std::string& err) {
    std::vector<unsigned char> file;
    {
        std::ifstream f(PathFromUtf8(path), std::ios::binary);
        if (!f) {
            err = "cannot decode image: " + path;
            return false;
        }
        file.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    if (file.empty()) {
        err = "cannot decode image: " + path;
        return false;
    }

    int w = 0, h = 0, comp = 0;
    unsigned char* data =
        stbi_load_from_memory(file.data(), (int)file.size(), &w, &h, &comp, 4);
    if (!data || w <= 0 || h <= 0) {
        if (data) stbi_image_free(data);
        err = "cannot decode image: " + path;
        return false;
    }

    // Composite over white and convert RGBA to the BGRA layout used below.
    std::vector<unsigned char> opaque((size_t)w * h * 4);
    for (size_t i = 0, n = (size_t)w * h; i < n; ++i) {
        int a = data[i * 4 + 3];
        opaque[i * 4 + 0] = (unsigned char)((data[i * 4 + 2] * a + 255 * (255 - a)) / 255);
        opaque[i * 4 + 1] = (unsigned char)((data[i * 4 + 1] * a + 255 * (255 - a)) / 255);
        opaque[i * 4 + 2] = (unsigned char)((data[i * 4 + 0] * a + 255 * (255 - a)) / 255);
        opaque[i * 4 + 3] = 255;
    }
    stbi_image_free(data);

    int nw = kImgW, nh = kImgH;
    if (w >= h) {
        nh = (int)std::max(1L, std::lround((double)kImgH * h / w));
    } else {
        nw = (int)std::max(1L, std::lround((double)kImgW * w / h));
    }
    std::vector<unsigned char> scaled((size_t)nw * nh * 4);
    if (nw <= w && nh <= h)
        ResizeArea(opaque.data(), w, h, scaled.data(), nw, nh);
    else
        ResizeBilinear(opaque.data(), w, h, scaled.data(), nw, nh);

    rgba.assign((size_t)kImgW * kImgH * 4, 255);
    int ox = (kImgW - nw) / 2, oy = (kImgH - nh) / 2;
    for (int y = 0; y < nh; ++y)
        std::memcpy(&rgba[((size_t)(y + oy) * kImgW + ox) * 4],
                    &scaled[(size_t)y * nw * 4], (size_t)nw * 4);
    CropToContent(rgba);
    return true;
}

// ---------------------------------------------------------------- features

static void RgbToHsv(float r, float g, float b, float& h, float& s, float& v) {
    float mx = std::max({r, g, b});
    float mn = std::min({r, g, b});
    float d = mx - mn;
    v = mx;
    s = (mx > 1e-6f) ? d / mx : 0.0f;
    if (d < 1e-6f) {
        h = 0.0f;
        return;
    }
    float hh;
    if (mx == r) {
        hh = std::fmod((g - b) / d + 6.0f, 6.0f);
    } else if (mx == g) {
        hh = (b - r) / d + 2.0f;
    } else {
        hh = (r - g) / d + 4.0f;
    }
    h = hh / 6.0f;
    if (h >= 1.0f) h -= 1.0f;
}

// Colour layout, per-cell colour statistics, gradient orientation and edge energy.
static void ExtractFeatures(const std::vector<unsigned char>& px, std::vector<float>& out) {
    const int W = kImgW, H = kImgH, N = W * H;
    out.assign(fe::Dim, 0.0f);

    std::vector<float> r(N), g(N), b(N), h(N), s(N), v(N), gray(N), mag(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        float R = px[(size_t)i * 4 + 2] / 255.0f;
        float G = px[(size_t)i * 4 + 1] / 255.0f;
        float B = px[(size_t)i * 4 + 0] / 255.0f;
        float A = px[(size_t)i * 4 + 3] / 255.0f;
        // Composite over white so transparent PNGs stay comparable with opaque JPEGs.
        R = R * A + (1.0f - A);
        G = G * A + (1.0f - A);
        B = B * A + (1.0f - A);
        r[i] = R;
        g[i] = G;
        b[i] = B;
        RgbToHsv(R, G, B, h[i], s[i], v[i]);
        gray[i] = 0.299f * R + 0.587f * G + 0.114f * B;
    }

    double orient[fe::ORI] = {0};
    double orientSum = 0.0;
    double magSum = 0.0;
    int magCount = 0;
    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            float gx = (gray[(size_t)(y - 1) * W + x + 1] + 2.0f * gray[(size_t)y * W + x + 1] +
                        gray[(size_t)(y + 1) * W + x + 1]) -
                       (gray[(size_t)(y - 1) * W + x - 1] + 2.0f * gray[(size_t)y * W + x - 1] +
                        gray[(size_t)(y + 1) * W + x - 1]);
            float gy = (gray[(size_t)(y + 1) * W + x - 1] + 2.0f * gray[(size_t)(y + 1) * W + x] +
                        gray[(size_t)(y + 1) * W + x + 1]) -
                       (gray[(size_t)(y - 1) * W + x - 1] + 2.0f * gray[(size_t)(y - 1) * W + x] +
                        gray[(size_t)(y - 1) * W + x + 1]);
            float m = std::sqrt(gx * gx + gy * gy);
            mag[(size_t)y * W + x] = m;
            float ang = std::atan2(gy, gx);
            if (ang < 0.0f) ang += 6.28318530718f;
            int bin = (int)(ang / 6.28318530718f * fe::ORI);
            if (bin >= fe::ORI) bin = fe::ORI - 1;
            orient[bin] += m;
            orientSum += m;
            magSum += m;
            ++magCount;
        }
    }

    // Hue histogram weighted by saturation and value.
    double hue[fe::HB] = {0};
    double hueSum = 0.0;
    for (int i = 0; i < N; ++i) {
        int bin = (int)(h[i] * fe::HB);
        if (bin >= fe::HB) bin = fe::HB - 1;
        double wgt = (double)s[i] * v[i];
        hue[bin] += wgt;
        hueSum += wgt;
    }

    double sat[fe::SB] = {0}, val[fe::VB] = {0};
    double hs[fe::HSH][fe::HSS] = {};
    double hsSum = 0.0;
    for (int i = 0; i < N; ++i) {
        int sb = (int)(s[i] * fe::SB);
        if (sb >= fe::SB) sb = fe::SB - 1;
        int vb = (int)(v[i] * fe::VB);
        if (vb >= fe::VB) vb = fe::VB - 1;
        sat[sb] += 1.0;
        val[vb] += 1.0;

        int hb = (int)(h[i] * fe::HSH);
        if (hb >= fe::HSH) hb = fe::HSH - 1;
        int s3 = (s[i] < 0.33f) ? 0 : (s[i] < 0.66f ? 1 : 2);
        hs[hb][s3] += v[i];
        hsSum += v[i];
    }

    int k = 0;
    for (int i = 0; i < fe::HB; ++i) out[k++] = (float)(hueSum > 1e-9 ? hue[i] / hueSum : 1.0 / fe::HB);
    for (int i = 0; i < fe::SB; ++i) out[k++] = (float)(sat[i] / N);
    for (int i = 0; i < fe::VB; ++i) out[k++] = (float)(val[i] / N);
    for (int i = 0; i < fe::HSH; ++i)
        for (int j = 0; j < fe::HSS; ++j)
            out[k++] = (float)(hsSum > 1e-9 ? hs[i][j] / hsSum : 1.0 / (fe::HSH * fe::HSS));

    // 3x3 grid: mean colour, saturation, value and edge energy in each cell.
    for (int cy = 0; cy < 3; ++cy) {
        int y0 = cy * H / 3, y1 = (cy + 1) * H / 3;
        for (int cx = 0; cx < 3; ++cx) {
            int x0 = cx * W / 3, x1 = (cx + 1) * W / 3;
            double sr = 0, sg = 0, sb2 = 0, ss = 0, sv = 0, sm = 0;
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t i = (size_t)y * W + x;
                    sr += r[i];
                    sg += g[i];
                    sb2 += b[i];
                    ss += s[i];
                    sv += v[i];
                    sm += mag[i];
                    ++cnt;
                }
            }
            out[k++] = cnt ? (float)(sr / cnt) : 0.0f;
            out[k++] = cnt ? (float)(sg / cnt) : 0.0f;
            out[k++] = cnt ? (float)(sb2 / cnt) : 0.0f;
            out[k++] = cnt ? (float)(ss / cnt) : 0.0f;
            out[k++] = cnt ? (float)(sv / cnt) : 0.0f;
            out[k++] = cnt ? (float)(sm / cnt) : 0.0f;
        }
    }

    // Global colour statistics.
    double mr = 0, mg = 0, mb = 0, mr2 = 0, mg2 = 0, mb2 = 0;
    for (int i = 0; i < N; ++i) {
        mr += r[i];
        mg += g[i];
        mb += b[i];
        mr2 += (double)r[i] * r[i];
        mg2 += (double)g[i] * g[i];
        mb2 += (double)b[i] * b[i];
    }
    mr /= N;
    mg /= N;
    mb /= N;
    float dr = (float)std::sqrt(std::max(0.0, mr2 / N - mr * mr));
    float dg = (float)std::sqrt(std::max(0.0, mg2 / N - mg * mg));
    float db = (float)std::sqrt(std::max(0.0, mb2 / N - mb * mb));
    out[k++] = (float)mr;
    out[k++] = (float)mg;
    out[k++] = (float)mb;
    out[k++] = dr;
    out[k++] = dg;
    out[k++] = db;

    for (int i = 0; i < fe::ORI; ++i)
        out[k++] = (float)(orientSum > 1e-9 ? orient[i] / orientSum : 1.0 / fe::ORI);
    out[k++] = magCount ? (float)(magSum / magCount) : 0.0f;
}

// Eight views of one training image: identity, mirror, two exposures and four shifts.
static std::vector<std::vector<unsigned char>> MakeVariants(const std::vector<unsigned char>& in) {
    const int W = kImgW, H = kImgH;
    std::vector<std::vector<unsigned char>> vars;
    vars.reserve(8);

    vars.push_back(in);

    std::vector<unsigned char> flipped(in.size());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            std::memcpy(&flipped[((size_t)y * W + x) * 4], &in[((size_t)y * W + (W - 1 - x)) * 4], 4);
    vars.push_back(std::move(flipped));

    for (float gain : {0.80f, 1.20f}) {
        std::vector<unsigned char> tmp(in.size());
        for (size_t i = 0; i < in.size(); i += 4) {
            for (int c = 0; c < 3; ++c) {
                float val = in[i + c] * gain;
                tmp[i + c] = (unsigned char)(val > 255.0f ? 255.0f : val);
            }
            tmp[i + 3] = in[i + 3];
        }
        vars.push_back(std::move(tmp));
    }

    const int shifts[4][2] = {{4, 0}, {-4, 0}, {0, 4}, {0, -4}};
    for (const auto& sh : shifts) {
        std::vector<unsigned char> tmp(in.size());
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int sy = std::min(H - 1, std::max(0, y - sh[1]));
                int sx = std::min(W - 1, std::max(0, x - sh[0]));
                std::memcpy(&tmp[((size_t)y * W + x) * 4], &in[((size_t)sy * W + sx) * 4], 4);
            }
        }
        vars.push_back(std::move(tmp));
    }
    return vars;
}

// ---------------------------------------------------------------- model

struct Model {
    int dim = 0;
    std::vector<std::string> names;
    std::vector<float> mean, stddev, weight;
    std::vector<std::vector<float>> centroid;  // classes x dim
    float sigma2 = 1.0f;  // mean weighted within-class spread
};

// All integers and floats are stored little-endian so models move between hosts.
static void WriteU32(std::ofstream& f, uint32_t v) {
    char b[4] = {(char)(v & 0xFF), (char)((v >> 8) & 0xFF), (char)((v >> 16) & 0xFF),
                 (char)((v >> 24) & 0xFF)};
    f.write(b, 4);
}

static bool ReadU32(std::ifstream& f, uint32_t& v) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    if (!f) return false;
    v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return true;
}

static void WriteF(std::ofstream& f, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    WriteU32(f, bits);
}

static bool ReadF(std::ifstream& f, float& v) {
    uint32_t bits = 0;
    if (!ReadU32(f, bits)) return false;
    std::memcpy(&v, &bits, 4);
    return true;
}

static bool SaveModel(const std::string& path, const Model& m, std::string& err) {
    std::ofstream f(PathFromUtf8(path), std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open the model file for writing: " + path;
        return false;
    }
    f.write("IMGSNS10", 8);
    WriteU32(f, (uint32_t)m.dim);
    WriteU32(f, (uint32_t)m.names.size());
    for (const auto& name : m.names) {
        WriteU32(f, (uint32_t)name.size());
        if (!name.empty()) f.write(name.data(), name.size());
    }
    WriteF(f, m.sigma2);
    for (int d = 0; d < m.dim; ++d) WriteF(f, m.mean[d]);
    for (int d = 0; d < m.dim; ++d) WriteF(f, m.stddev[d]);
    for (int d = 0; d < m.dim; ++d) WriteF(f, m.weight[d]);
    for (size_t c = 0; c < m.centroid.size(); ++c)
        for (int d = 0; d < m.dim; ++d) WriteF(f, m.centroid[c][d]);
    f.flush();
    if (!f.good()) {
        err = "failed while writing the model file: " + path;
        return false;
    }
    return true;
}

static bool LoadModel(const std::string& path, Model& m, std::string& err) {
    std::ifstream f(PathFromUtf8(path), std::ios::binary);
    if (!f) {
        err = "cannot open the model file: " + path;
        return false;
    }
    char magic[8];
    f.read(magic, 8);
    if (!f.good() || std::memcmp(magic, "IMGSNS10", 8) != 0) {
        err = "not a valid model file: " + path;
        return false;
    }
    uint32_t dim = 0, cls = 0;
    if (!ReadU32(f, dim) || !ReadU32(f, cls)) {
        err = "corrupted model file: " + path;
        return false;
    }
    if (dim != (uint32_t)fe::Dim || cls < 2 || cls > 256) {
        err = "unsupported model file: " + path;
        return false;
    }
    m.dim = (int)dim;
    m.names.clear();
    for (uint32_t c = 0; c < cls; ++c) {
        uint32_t len = 0;
        if (!ReadU32(f, len) || len > 4096) {
            err = "corrupted model file: " + path;
            return false;
        }
        std::string u(len, '\0');
        if (len) f.read(u.data(), len);
        if (!f.good()) {
            err = "corrupted model file: " + path;
            return false;
        }
        m.names.push_back(u);
    }
    if (!ReadF(f, m.sigma2)) {
        err = "corrupted model file: " + path;
        return false;
    }
    m.mean.assign(m.dim, 0.0f);
    m.stddev.assign(m.dim, 1.0f);
    m.weight.assign(m.dim, 1.0f);
    for (int d = 0; d < m.dim; ++d)
        if (!ReadF(f, m.mean[d])) { err = "corrupted model file: " + path; return false; }
    for (int d = 0; d < m.dim; ++d)
        if (!ReadF(f, m.stddev[d])) { err = "corrupted model file: " + path; return false; }
    for (int d = 0; d < m.dim; ++d)
        if (!ReadF(f, m.weight[d])) { err = "corrupted model file: " + path; return false; }

    m.centroid.assign(cls, std::vector<float>(m.dim, 0.0f));
    for (uint32_t c = 0; c < cls; ++c)
        for (int d = 0; d < m.dim; ++d)
            if (!ReadF(f, m.centroid[c][d])) { err = "corrupted model file: " + path; return false; }

    if (m.sigma2 <= 0.0f || !std::isfinite(m.sigma2)) m.sigma2 = 1.0f;
    return true;
}

// ---------------------------------------------------------------- classifier

static float WeightedDistance(const std::vector<float>& a, const std::vector<float>& b,
                              const std::vector<float>& w) {
    double sum = 0.0, wsum = 0.0;
    for (size_t d = 0; d < a.size(); ++d) {
        double diff = (double)a[d] - b[d];
        sum += w[d] * diff * diff;
        wsum += w[d];
    }
    return wsum > 1e-12 ? (float)(sum / wsum) : 0.0f;
}

struct Prediction {
    std::vector<float> confidence;  // 0..1 per class
    int top = 0;
};

static Prediction Predict(const Model& m, const std::vector<float>& raw) {
    std::vector<float> x(m.dim, 0.0f);
    for (int d = 0; d < m.dim; ++d)
        x[d] = (raw[d] - m.mean[d]) / (m.stddev[d] > 1e-6f ? m.stddev[d] : 1.0f);

    const int C = (int)m.names.size();
    std::vector<float> dist(C, 0.0f);
    int nearest = 0;
    for (int c = 0; c < C; ++c) {
        dist[c] = WeightedDistance(x, m.centroid[c], m.weight);
        if (dist[c] < dist[nearest]) nearest = c;
    }

    // Softmax over class distances: this is the relative class probability.
    std::vector<float> p(C, 0.0f);
    double sum = 0.0;
    for (int c = 0; c < C; ++c) {
        p[c] = (float)std::exp(-(double)(dist[c] - dist[nearest]) / (2.0 * m.sigma2));
        sum += p[c];
    }
    for (int c = 0; c < C; ++c) p[c] = (float)(p[c] / sum);

    // Novelty gate: an image far outside the trained classes must not look confident.
    // The distance is expressed in units of the average within-class spread.
    const float r = dist[nearest] / m.sigma2;
    float gate = 1.0f;
    if (r > 6.0f) gate = (float)std::exp(-0.15 * ((double)r - 6.0));

    Prediction out;
    out.confidence.assign(C, 0.0f);
    for (int c = 0; c < C; ++c) out.confidence[c] = p[c] * gate;
    out.top = (int)(std::max_element(out.confidence.begin(), out.confidence.end()) -
                    out.confidence.begin());
    return out;
}

// ---------------------------------------------------------------- helpers

static int PercentOf(float v) {
    int p = (int)std::lround((double)v * 100.0);
    if (p < 0) p = 0;
    if (p > 100) p = 100;
    return p;
}

static std::string FormatFloat(float v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", (double)v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

static std::string FormatOne(float v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f", (double)v);
    return std::string(buf);
}

static bool ParseInt(const std::string& s, int& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    long x = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    v = (int)x;
    return true;
}

static void PrintUsage() {
    Out("imgsense - a simple image recognition tool\n\n");
    Out("Usage:\n");
    Out("  imgsense train <model file>\n");
    Out("  imgsense test <model file> <image file> [threshold 10-90]\n");
    Out("  imgsense help\n");
    Out("  imgsense version\n\n");
    Out("Supported image formats: PNG, JPEG\n");
}

// ---------------------------------------------------------------- training

struct TrainImage {
    std::vector<unsigned char> rgba;
};

struct TrainClass {
    std::string name;
    std::vector<TrainImage> images;
};

static int DoTrain(const std::string& modelPath) {
    int types = 0;
    while (true) {
        Out("Types: ");
        std::string line;
        if (!ReadLine(line)) {
            Out("\nError: input closed.\n");
            return 1;
        }
        line = Trim(line);
        if (ParseInt(line, types) && types >= 2 && types <= 256) break;
        Out("Please enter a number between 2 and 256.\n");
    }
    Out("\n");

    std::vector<TrainClass> classes;
    for (int t = 0; t < types; ++t) {
        TrainClass tc;
        while (true) {
            Out("Name Of Type " + std::to_string(t + 1) + ": ");
            std::string name;
            if (!ReadLine(name)) {
                Out("\nError: input closed.\n");
                return 1;
            }
            tc.name = Trim(name);
            if (!tc.name.empty()) break;
        }

        Out("Image Files Of Type " + std::to_string(t + 1) + ": ");
        std::string list;
        if (!ReadLine(list)) {
            Out("\nError: input closed.\n");
            return 1;
        }

        std::vector<std::string> paths;
        size_t start = 0;
        while (start <= list.size()) {
            size_t bar = list.find('|', start);
            size_t len = (bar == std::string::npos) ? std::string::npos : bar - start;
            std::string item = Trim(list.substr(start, len));
            if (!item.empty()) paths.push_back(item);
            if (bar == std::string::npos) break;
            start = bar + 1;
        }
        if (paths.empty()) {
            Out("Error: no image files were given for type \"" + tc.name + "\".\n");
            return 1;
        }

        for (const auto& p : paths) {
            std::vector<unsigned char> rgba;
            std::string e;
            if (!LoadImage(p, rgba, e)) {
                Out("Warning: " + e + " (skipped)\n");
                continue;
            }
            TrainImage img;
            img.rgba = std::move(rgba);
            tc.images.push_back(std::move(img));
        }
        if (tc.images.empty()) {
            Out("Error: no usable image for type \"" + tc.name + "\".\n");
            return 1;
        }
        classes.push_back(std::move(tc));
        Out("\n");
    }

    Out("Feature dimension: " + std::to_string(fe::Dim) + "\n");
    int imageCount = 0;
    for (const auto& c : classes) imageCount += (int)c.images.size();
    Out("Loaded images: " + std::to_string(imageCount) + "\n");
    for (const auto& c : classes)
        Out("  " + c.name + ": " + std::to_string(c.images.size()) + " image(s)\n");
    Out("\nAugmenting images (mirror, exposure, shift)...\n");

    std::vector<std::vector<float>> samples;
    std::vector<int> sampleCls;
    for (int c = 0; c < (int)classes.size(); ++c) {
        for (const auto& img : classes[c].images) {
            for (const auto& variant : MakeVariants(img.rgba)) {
                std::vector<float> f;
                ExtractFeatures(variant, f);
                samples.push_back(std::move(f));
                sampleCls.push_back(c);
            }
        }
    }
    const int M = (int)samples.size();
    Out("Training samples: " + std::to_string(M) + " (" +
        std::to_string(M / imageCount) + " per image)\n");

    const int D = fe::Dim;
    std::vector<float> mean(D, 0.0f);
    for (const auto& s : samples)
        for (int d = 0; d < D; ++d) mean[d] += s[d];
    for (int d = 0; d < D; ++d) mean[d] /= (float)M;

    std::vector<float> stddev(D, 0.0f);
    for (const auto& s : samples)
        for (int d = 0; d < D; ++d) {
            float diff = s[d] - mean[d];
            stddev[d] += diff * diff;
        }
    for (int d = 0; d < D; ++d) {
        stddev[d] = std::sqrt(stddev[d] / (float)M);
        if (stddev[d] < 0.02f) stddev[d] = 0.02f;
    }

    for (auto& s : samples)
        for (int d = 0; d < D; ++d) s[d] = (s[d] - mean[d]) / stddev[d];

    const int C = (int)classes.size();
    std::vector<std::vector<float>> centroid(C, std::vector<float>(D, 0.0f));
    std::vector<int> counts(C, 0);
    for (int i = 0; i < M; ++i) {
        ++counts[sampleCls[i]];
        for (int d = 0; d < D; ++d) centroid[sampleCls[i]][d] += samples[i][d];
    }
    for (int c = 0; c < C; ++c)
        for (int d = 0; d < D; ++d) centroid[c][d] /= (float)counts[c];

    // Fisher-style weights: dimensions that separate classes get more influence.
    std::vector<float> sb(D, 0.0f), sw(D, 0.0f);
    for (int c = 0; c < C; ++c)
        for (int d = 0; d < D; ++d) sb[d] += (float)counts[c] * centroid[c][d] * centroid[c][d] / (float)M;
    for (int i = 0; i < M; ++i)
        for (int d = 0; d < D; ++d) {
            float diff = samples[i][d] - centroid[sampleCls[i]][d];
            sw[d] += diff * diff / (float)M;
        }
    double meanSb = 0.0, meanSw = 0.0;
    for (int d = 0; d < D; ++d) {
        meanSb += sb[d];
        meanSw += sw[d];
    }
    meanSb /= D;
    meanSw /= D;
    const float lambda = (float)(0.30 * meanSb) + 1e-6f;

    Model model;
    model.dim = D;
    model.mean = mean;
    model.stddev = stddev;
    model.centroid = centroid;
    model.weight.assign(D, 1.0f);
    double wsum = 0.0;
    for (int d = 0; d < D; ++d) {
        model.weight[d] = sb[d] / (sw[d] + lambda);
        wsum += model.weight[d];
    }
    for (int d = 0; d < D; ++d) {
        model.weight[d] = (float)(model.weight[d] * D / wsum);
        model.weight[d] = std::min(20.0f, std::max(0.02f, model.weight[d]));
    }

    // Average within-class spread in the weighted space.
    double sigma2 = 0.0;
    for (int i = 0; i < M; ++i)
        sigma2 += WeightedDistance(samples[i], centroid[sampleCls[i]], model.weight);
    model.sigma2 = (float)std::max(1e-4, sigma2 / M);

    model.names.clear();
    for (auto& c : classes) model.names.push_back(c.name);

    // Training accuracy on all augmented samples.
    int correct = 0;
    for (int i = 0; i < M; ++i) {
        std::vector<float> raw(samples[i].size());
        for (int d = 0; d < D; ++d) raw[d] = samples[i][d] * stddev[d] + mean[d];
        Prediction p = Predict(model, raw);
        if (p.top == sampleCls[i]) ++correct;
    }

    std::string err;
    if (!SaveModel(modelPath, model, err)) {
        Out("Error: " + err + "\n");
        return 1;
    }
    std::filesystem::path mp(PathFromUtf8(modelPath));
    std::error_code ec;
    uint64_t bytes = std::filesystem::file_size(mp, ec);

    Out("\nWithin-class spread: " + FormatFloat(model.sigma2) + "\n");
    Out("Training accuracy: " + FormatOne((float)correct / M * 100.0f) + "%\n");
    Out("Model saved: " + modelPath + " (" + std::to_string(bytes) + " bytes)\n");
    return 0;
}

// ---------------------------------------------------------------- testing

static int DoTest(const std::string& modelPath, const std::string& imagePath, int threshold) {
    Model model;
    std::string err;
    if (!LoadModel(modelPath, model, err)) {
        Out("Error: " + err + "\n");
        return 1;
    }

    std::vector<unsigned char> rgba;
    if (!LoadImage(imagePath, rgba, err)) {
        Out("Error: " + err + "\n");
        return 1;
    }

    std::vector<float> feat;
    ExtractFeatures(rgba, feat);
    Prediction pred = Predict(model, feat);

    for (size_t c = 0; c < model.names.size(); ++c)
        Out(model.names[c] + ": " + std::to_string(PercentOf(pred.confidence[c])) + "%\n");

    Out("\n");
    if (PercentOf(pred.confidence[pred.top]) >= threshold)
        Out("Final Type: " + model.names[pred.top] + "\n");
    else
        Out("Final Type: I am not sure\n");
    return 0;
}

// ---------------------------------------------------------------- entry point

static int Run(const std::vector<std::string>& args) {
    if (args.size() < 2) {
        PrintUsage();
        return 1;
    }

    const std::string& cmd = args[1];

    if (cmd == "train") {
        std::string path;
        for (size_t i = 2; i < args.size(); ++i) {
            if (i > 2) path += " ";
            path += args[i];
        }
        if (path.empty()) {
            Out("Error: model file path is required.\n\n");
            PrintUsage();
            return 1;
        }
        return DoTrain(path);
    }

    if (cmd == "test") {
        if (args.size() < 4) {
            Out("Error: model file and image file are required.\n\n");
            PrintUsage();
            return 1;
        }
        std::string modelPath = args[2];
        int threshold = 67;
        size_t last = args.size() - 1;
        int v = 0;
        if (args.size() >= 5 && ParseInt(args[last], v)) {
            if (v < 10 || v > 90) {
                Out("Error: threshold must be an integer between 10 and 90.\n");
                return 1;
            }
            threshold = v;
            --last;
        }
        std::string imagePath;
        for (size_t i = 3; i <= last; ++i) {
            if (i > 3) imagePath += " ";
            imagePath += args[i];
        }
        if (imagePath.empty()) {
            Out("Error: image file path is required.\n\n");
            PrintUsage();
            return 1;
        }
        return DoTest(modelPath, imagePath, threshold);
    }

    if (cmd == "help") {
        PrintUsage();
        return 0;
    }

    if (cmd == "version") {
        Out(std::string(kVersion) + "\n");
        return 0;
    }

    Out("Unknown command: " + cmd + "\n\n");
    PrintUsage();
    return 1;
}

#if defined(_WIN32)
// Switches the console to UTF-8 for the duration of the run and restores it afterwards.
struct ConsoleCodePageGuard {
    UINT output = 0;
    UINT input = 0;
    ConsoleCodePageGuard() {
        output = GetConsoleOutputCP();
        input = GetConsoleCP();
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
    }
    ~ConsoleCodePageGuard() {
        if (output) SetConsoleOutputCP(output);
        if (input) SetConsoleCP(input);
    }
};

int wmain(int argc, wchar_t** argv) {
    ConsoleCodePageGuard codePage;
    std::vector<std::string> args;
    args.reserve((size_t)argc);
    for (int i = 0; i < argc; ++i) args.push_back(WideToUtf8(argv[i]));
    return Run(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args(argv, argv + argc);
    return Run(args);
}
#endif
