#include "SceneMotionPath.h"
#include "SceneMesh.h"
#include "SpecTexs.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

using namespace wallpaper;
using namespace Eigen;

namespace
{
constexpr float kEpsilon = std::numeric_limits<float>::epsilon();
// At the highest quality the control polygon may deviate by a quarter of a
// local unit and the tangent by about three degrees. Each lower setting
// doubles both tolerances. Bound subdivision work even for coincident handles.
constexpr float kPositionErrorSquared = 0.25f * 0.25f;
constexpr float kTangentSineSquared = 0.0025f;
constexpr int kMaxQuality = 2;
constexpr int kMaxSubdivisionDepth = 10;
constexpr size_t kSubdivisionSampleBudget = 65536;

Vector3f PathTangent(const Vector3f& before, const Vector3f& after) {
    const float a = before.norm();
    const float b = after.norm();
    if (a <= kEpsilon) return after.normalized();
    if (b <= kEpsilon) return before.normalized();
    // Weight the two unit directions by the opposite edge lengths. This keeps a
    // closely spaced pair of points from overshooting a much longer adjacent edge.
    return (before * (b / a) + after * (a / b)).normalized();
}

void SetHandles(std::vector<SceneMotionPath::Point>& points, size_t index, bool closed) {
    using Mode = SceneMotionPath::Mode;
    auto& point = points[index];
    switch (point.mode) {
    case Mode::Free: return;
    case Mode::Mirrored:
        point.incoming = -point.outgoing;
        return;
    case Mode::Linear:
        point.incoming.setZero();
        point.outgoing.setZero();
        return;
    case Mode::Automatic: break;
    }

    const auto count = points.size();
    Vector3f before = point.position - points[(index + count - 1) % count].position;
    Vector3f after = points[(index + 1) % count].position - point.position;
    if (!closed && index == 0) before = after;
    if (!closed && index == count - 1) after = before;
    Vector3f tangent = PathTangent(before, after);
    if (!closed && count > 2) {
        // An open endpoint has only one edge. Extrapolate the missing direction
        // from the next interior point to preserve the turn at the end of the path.
        if (index == 0) {
            const auto next = PathTangent(after, points[2].position - points[1].position);
            tangent = (2.0f * after.normalized() - next).normalized();
        } else if (index == count - 1) {
            const auto prev = PathTangent(points[index - 1].position - points[index - 2].position,
                                          before);
            tangent = (2.0f * before.normalized() - prev).normalized();
        }
    }
    const auto length = [&tangent](const Vector3f& edge) {
        const float cosine = std::clamp(tangent.dot(edge.normalized()), 0.0f, 1.0f);
        return edge.norm() / (1.5f * (1.0f + cosine));
    };
    point.incoming = -tangent * length(before);
    point.outgoing = tangent * length(after);
}

struct Cubic {
    Vector3f a, b, c, d;

    bool FlatEnough(float scale_squared) const {
        const Vector3f chord = d - a;
        const float squared = chord.squaredNorm();
        const auto close = [&](const Vector3f& point) {
            const float t = squared > kEpsilon
                ? std::clamp((point - a).dot(chord) / squared, 0.0f, 1.0f) : 0.0f;
            return (point - a - chord * t).squaredNorm() <= kPositionErrorSquared * scale_squared;
        };
        const auto aligned = [&](const Vector3f& direction) {
            return direction.cross(chord).squaredNorm() <=
                   kTangentSineSquared * scale_squared * squared * direction.squaredNorm();
        };
        return close(b) && close(c) && aligned(b - a) && aligned(d - c);
    }
};

void PrepareStrip(SceneMesh& mesh, size_t vertex_count) {
    // A scrolling surface normally retains its topology. Its published draws
    // share the vertex payload, while the original rectangular source must
    // stay independent even when a straight strip also has four vertices.
    if (mesh.IsPathStrip() && mesh.HasCpuPayload() &&
        mesh.GetVertexArray(0).VertexCount() == vertex_count) return;

    SceneMesh strip;
    strip.AddVertexArray(SceneVertexArray({ { WE_IN_POSITION.data(), VertexType::FLOAT3 },
                                            { WE_IN_TEXCOORD.data(), VertexType::FLOAT2 } },
                                          vertex_count));
    const auto quads = vertex_count / 2 - 1;
    SceneIndexArray indices(2 * quads);
    for (uint32_t i = 0; i < quads; ++i) {
        const uint32_t base = 2 * i;
        const std::array quad { base + 3, base + 2, base + 1, base + 1, base + 2, base };
        indices.Assign(i * quad.size(), quad);
    }
    strip.SetIndexElementBytes(sizeof(uint32_t));
    strip.AddIndexArray(std::move(indices));
    strip.SetPathStrip();
    mesh.ChangeMeshDataFrom(strip);
}
} // namespace

void SceneMotionPath::Append(const Vector3f& position, const Vector3f& tangent) {
    const float distance = m_samples.empty() ? 0.0f :
        m_samples.back().distance + (position - m_samples.back().position).norm();
    m_samples.push_back({ position, tangent.normalized(), distance });
}

SceneMotionPath::SceneMotionPath(std::vector<Point> points, bool closed, int quality)
    : m_closed(closed) {
    if (points.size() < 2) return;
    for (size_t i = 0; i < points.size(); ++i) SetHandles(points, i, closed);
    const size_t segments = points.size() - (closed ? 0 : 1);
    const float scale = std::ldexp(1.0f, kMaxQuality - std::clamp(quality, 0, kMaxQuality));
    // Subdivide only curved portions, limiting the work per segment for large paths.
    int depth = kMaxSubdivisionDepth;
    while (depth > 0 && segments > kSubdivisionSampleBudget / ((1u << depth) + 1)) --depth;
    const auto flatten = [&](auto& self, const Cubic& curve, int remaining) -> void {
        const auto& [a, b, c, d] = curve;
        if (!remaining || curve.FlatEnough(scale * scale)) {
            Append(d, d == c ? d - a : d - c);
            return;
        }
        const Vector3f ab = (a + b) * 0.5f;
        const Vector3f bc = (b + c) * 0.5f;
        const Vector3f cd = (c + d) * 0.5f;
        const Vector3f left = (ab + bc) * 0.5f;
        const Vector3f right = (bc + cd) * 0.5f;
        const Vector3f middle = (left + right) * 0.5f;
        self(self, { a, ab, left, middle }, remaining - 1);
        self(self, { middle, right, cd, d }, remaining - 1);
    };
    for (size_t i = 0; i < segments; ++i) {
        const auto& start = points[i];
        const auto& end = points[(i + 1) % points.size()];
        // Keep both directions at a corner. An interval leaving this point must use
        // the outgoing tangent even when the incoming segment ends at the same distance.
        Append(start.position, start.outgoing.isZero() ? end.position - start.position
                                                       : start.outgoing);
        flatten(flatten, { start.position, start.position + start.outgoing,
                           end.position + end.incoming, end.position }, depth);
    }
}

bool SceneMotionPath::HasLength() const {
    return !m_samples.empty() && std::isfinite(m_samples.back().distance) &&
           m_samples.back().distance > kEpsilon;
}

Matrix4d SceneMotionPath::Transform(float progress, bool align) const {
    if (m_samples.empty() || !std::isfinite(progress)) return Matrix4d::Identity();
    progress = m_closed ? progress - std::floor(progress) : std::clamp(progress, 0.0f, 1.0f);
    const float distance = progress * m_samples.back().distance;
    auto it = std::lower_bound(m_samples.begin(), m_samples.end(), distance,
                               [](const Sample& s, float d) { return s.distance < d; });
    if (it == m_samples.end()) --it;
    const auto& a = it == m_samples.begin() ? *it : *std::prev(it);
    const auto& b = *it;
    const float span = b.distance - a.distance;
    const float t = span > kEpsilon ? (distance - a.distance) / span : 0.0f;
    Affine3d pose = Affine3d::Identity();
    pose.translation() = (a.position + t * (b.position - a.position)).cast<double>();
    if (align) {
        // Height changes affect travelled distance. The heading rotates in the path
        // plane, so a jump or slope never pitches a camera parented to the follower.
        const Vector3f heading = a.tangent + t * (b.tangent - a.tangent);
        pose.rotate(AngleAxisd(std::atan2(heading.y(), heading.x()), Vector3d::UnitZ()));
    }
    return pose.matrix();
}

bool SceneMotionPath::BuildStrip(SceneMesh& mesh, const ScenePathDeformation& deformation,
                                 const std::array<float, 2>& size) const {
    if (!HasLength()) return false;
    const float total = m_samples.back().distance;
    const float width = deformation.width > 0 ? deformation.width : size[1];
    const float length = deformation.length > 0 ? deformation.length : size[0];
    if (!(width > 0 && length > kEpsilon) || !std::isfinite(width) || !std::isfinite(length) ||
        !std::isfinite(deformation.progress)) return false;

    // The moving window has its own length. On an open curve the two alignment
    // flags decide whether each endpoint starts inside the path or just outside.
    // Clipping the window also clips its UVs, so longer text scrolls through the
    // same visible surface without being compressed to fit.
    const float progress = std::clamp(deformation.progress, 0.0f, 1.0f);
    const float extent = m_closed ? std::min(length, total) : length;
    const float start = m_closed ? progress * total - extent :
        std::lerp(deformation.align_start ? 0.0f : -extent,
                  deformation.align_end ? total - extent : total, progress);
    const float end = start + extent;
    // Each clipped interval contributes its two endpoints and the samples
    // strictly between them. A closed path can straddle its seam.
    struct Interval {
        float left, right, offset;
        std::vector<Sample>::const_iterator first, last;
        size_t columns() const { return 2 + static_cast<size_t>(last - first); }
    };
    const auto clip = [&](float offset) {
        const float left = std::clamp(start - offset, 0.0f, total);
        const float right = std::clamp(end - offset, 0.0f, total);
        auto first = std::ranges::upper_bound(m_samples, left, {}, &Sample::distance);
        if (first == m_samples.end()) --first;
        auto last = std::ranges::lower_bound(first, m_samples.end(), right, {}, &Sample::distance);
        return Interval { left, right, offset, first, last };
    };
    const auto wrapped = m_closed && start < 0 ? std::optional(clip(-total)) : std::nullopt;
    const auto visible = clip(0);
    PrepareStrip(mesh, 2 * (visible.columns() + (wrapped ? wrapped->columns() : 0)));
    auto& vertices = mesh.GetVertexArray(0);
    size_t vertex = 0;
    Vector3f low = Vector3f::Constant(std::numeric_limits<float>::max());
    Vector3f high = -low;
    const auto append = [&](const Sample& a, const Sample& b, float distance, float offset) {
        const float span = b.distance - a.distance;
        const float t = span > 0 ? (distance - a.distance) / span : 0.0f;
        const Vector3f center = a.position + t * (b.position - a.position);
        const Vector3f tangent = a.tangent + t * (b.tangent - a.tangent);
        const Vector3f side(-tangent.y(), tangent.x(), 0);
        const Vector3f half = side * (0.5f * width);
        const float u = std::clamp((distance + offset - start) / extent, 0.0f, 1.0f);
        for (float v : { 0.0f, 1.0f }) {
            const Vector3f p = center + (1.0f - 2.0f * v) * half;
            low = low.cwiseMin(p);
            high = high.cwiseMax(p);
            // Both attributes occupy one padded vector in the vertex stream.
            vertices.SetVertexs(vertex++, std::array { p.x(), p.y(), p.z(), 0.f, u, v, 0.f, 0.f });
        }
    };
    const auto write = [&](const Interval& span) {
        append(*std::prev(span.first), *span.first, span.left, span.offset);
        for (auto it = span.first; it != span.last; ++it)
            append(*it, *it, it->distance, span.offset);
        append(*std::prev(span.last), *span.last, span.right, span.offset);
    };
    if (wrapped) write(*wrapped);
    write(visible);
    mesh.SetBounds(low, high);
    mesh.SetDirty();
    return true;
}
