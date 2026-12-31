#include "SceneMotionPath.h"
#include "SceneMesh.h"
#include "SpecTexs.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>

using namespace wallpaper;
using namespace Eigen;

namespace
{
constexpr float kEpsilon = std::numeric_limits<float>::epsilon();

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
    if (point.mode == Mode::Free) return;
    if (point.mode == Mode::Mirrored) {
        point.incoming = -point.outgoing;
        return;
    }
    if (point.mode == Mode::Linear) {
        point.incoming.setZero();
        point.outgoing.setZero();
        return;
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
            return (point - a - chord * t).squaredNorm() <= 0.0625f * scale_squared;
        };
        const auto aligned = [&](const Vector3f& direction) {
            return direction.cross(chord).squaredNorm() <=
                   0.0025f * scale_squared * squared * direction.squaredNorm();
        };
        return close(b) && close(c) && aligned(b - a) && aligned(d - c);
    }
};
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
    const float scale = static_cast<float>(1 << (2 - std::clamp(quality, 0, 2)));
    // Subdivide only curved portions, limiting the work per segment for large paths.
    int depth = 10;
    while (depth > 0 && segments > 65536u / ((1u << depth) + 1)) --depth;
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
    if (m_samples.size() < 2) return false;
    const float total = m_samples.back().distance;
    const float width = deformation.width > 0 ? deformation.width : size[1];
    const float length = deformation.length > 0 ? deformation.length : size[0];
    if (!(total > kEpsilon && width > 0 && length > kEpsilon) ||
        !std::isfinite(total) || !std::isfinite(width) || !std::isfinite(length) ||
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
    std::vector<float> positions, uvs;
    std::vector<uint32_t> indices;
    Vector3f low = Vector3f::Constant(std::numeric_limits<float>::max());
    Vector3f high = -low;
    auto append = [&](const Sample& a, const Sample& b, float distance, float offset) {
        const float span = b.distance - a.distance;
        const float t = span > 0 ? (distance - a.distance) / span : 0.0f;
        const Vector3f center = a.position + t * (b.position - a.position);
        const Vector3f tangent = a.tangent + t * (b.tangent - a.tangent);
        const Vector3f side(-tangent.y(), tangent.x(), 0);
        const Vector3f half = side * (0.5f * width);
        const float u = std::clamp((distance + offset - start) / extent, 0.0f, 1.0f);
        const uint32_t column = static_cast<uint32_t>(positions.size() / 3);
        for (float v : { 0.0f, 1.0f }) {
            const Vector3f p = center + (1.0f - 2.0f * v) * half;
            low = low.cwiseMin(p);
            high = high.cwiseMax(p);
            positions.insert(positions.end(), p.data(), p.data() + 3);
            uvs.insert(uvs.end(), { u, v });
        }
        if (column) {
            indices.insert(indices.end(), { column + 1, column, column - 1,
                                            column - 1, column, column - 2 });
        }
    };
    auto interval = [&](float offset) {
        const float left = std::clamp(start - offset, 0.0f, total);
        const float right = std::clamp(end - offset, 0.0f, total);
        auto current = std::upper_bound(m_samples.begin(), m_samples.end(), left,
            [](float distance, const Sample& sample) { return distance < sample.distance; });
        if (current == m_samples.end()) --current;
        append(*std::prev(current), *current, left, offset);
        while (current->distance < right) {
            append(*current, *current, current->distance, offset);
            ++current;
        }
        append(*std::prev(current), *current, right, offset);
    };
    if (m_closed && start < 0) interval(-total);
    interval(0);

    SceneVertexArray vertices({ { WE_IN_POSITION.data(), VertexType::FLOAT3 },
                                { WE_IN_TEXCOORD.data(), VertexType::FLOAT2 } },
                              positions.size() / 3);
    vertices.SetVertex(WE_IN_POSITION, positions);
    vertices.SetVertex(WE_IN_TEXCOORD, uvs);
    SceneMesh strip;
    strip.AddVertexArray(std::move(vertices));
    strip.SetIndexElementBytes(4);
    strip.AddIndexArray(SceneIndexArray(indices));
    strip.SetBounds(low, high);
    strip.SetAnimatedGeometry();
    mesh.ChangeMeshDataFrom(strip);
    mesh.SetDirty();
    return true;
}
