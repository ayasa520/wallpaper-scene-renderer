#include "SceneCamera.h"
#include "SceneNode.h"
#include "Utils/Logging.h"
#include <algorithm>
#include <iostream>
#include "Utils/Eigen.h"

using namespace wallpaper;
using namespace Eigen;

Vector3d SceneCamera::GetPosition() const {
	Vector3d position = Vector3d::Zero();
	if (m_hasExplicitView) {
		position = m_explicitEye;
	} else if(m_node) {
		position = Affine3d(m_node->GetLocalTrans()) * Vector3d::Zero();
		if (!m_nodeCanvasCenter.isZero(0.0)) {
			// Publish the centered eye at scene precision. Cursor-driven particles use this
			// position between draws, so retaining extra bits here changes their motion.
			const Vector3f eye = position.cast<float>() + m_nodeCanvasCenter.cast<float>();
			position = eye.cast<double>();
		}
	}
	return position + m_shakeOffset;
}

Vector3d SceneCamera::GetDirection() const {
	if (m_hasExplicitView) {
		// Camera paths author eye/center/up directly. Returning the explicit direction keeps
		// frame uniforms synchronized with the same selected basis used for rendering.
		Vector3d direction = m_explicitCenter - m_explicitEye;
		if (direction.norm() > 1e-9) return direction.normalized();
		return -Vector3d::UnitZ();
	}
	if(m_node) {
		return (m_node->GetLocalTrans() * Vector4d(0.0f, 0.0f, -1.0f, 0.0f)).head<3>();
	}
	return -Vector3d::UnitZ();
}

Vector3d SceneCamera::GetUp() const {
	if (m_hasExplicitView) {
		if (m_explicitUp.norm() > 1e-9) return m_explicitUp.normalized();
	}
	return Vector3d::UnitY();
}

Matrix4d SceneCamera::GetViewMatrix() const {
	return m_viewMat;
}

Matrix4d SceneCamera::GetViewProjectionMatrix() const {
	return m_viewProjectionMat;
}

void SceneCamera::CalculateViewProjectionMatrix() {
	// CalculateViewMatrix
	{
		if (m_hasExplicitView) {
			// Path poses retain their authored look-at basis without an Euler-node conversion.
			// Centering a canvas belongs after that look-at, in destination space: adding the
			// same offset to eye/center would rotate the framing translation with the path basis.
			m_viewMat = LookAt(m_explicitEye + m_shakeOffset,
			                  m_explicitCenter + m_shakeOffset,
			                  m_explicitUp);
			m_viewMat.block<3, 1>(0, 3) += m_explicitViewOffset;
		} else if(m_node) {
			Affine3d nodeTrans(m_node->GetLocalTrans());
			Vector3d eye = nodeTrans * Vector3d::Zero() + m_shakeOffset;
			Vector3d center = nodeTrans * (-Vector3d::UnitZ()) + m_shakeOffset;
			Vector3d up = Vector3d::UnitY();
			m_viewMat = LookAt(eye, center, up);
			// Center the destination after constructing the view, just as for camera paths.
			m_viewMat.block<3, 1>(0, 3) -= m_nodeCanvasCenter;
		} else 
			m_viewMat = Matrix4d::Identity();
	};

	if(m_perspective) {
		m_projectionMat = Perspective(Radians(m_fov), m_aspect, m_nearClip, m_farClip);
	} else {
		double left = m_hasExplicitOrthoRect ? m_orthoLeft : -m_width/2.0f;
		double right = m_hasExplicitOrthoRect ? m_orthoRight : m_width/2.0f;
		double bottom = m_hasExplicitOrthoRect ? m_orthoBottom : -m_height/2.0f;
		double up = m_hasExplicitOrthoRect ? m_orthoTop : m_height/2.0f;
		m_projectionMat = Ortho(left, right, bottom, up, m_nearClip, m_farClip);
		if (m_canvasScale.x() > 0.0f) {
			m_projectionMat(0, 0) = m_canvasScale.x();
			m_projectionMat(1, 1) = m_canvasScale.y();
			m_viewProjectionMat =
				(m_projectionMat.cast<float>() * m_viewMat.cast<float>()).cast<double>();
			return;
		}
	}
	m_viewProjectionMat = m_projectionMat * m_viewMat;
}

void SceneCamera::SetCanvasFrame(double width, double height, double zoom) {
	// Layout and picking use the visible extent. Rasterization applies zoom
	// to the unzoomed projection scale at uniform precision. Reconstructing
	// that scale from the visible extent shifts subpixel samples near edges.
	m_width = std::max(1.0, width / zoom);
	m_height = std::max(1.0, height / zoom);
	m_aspect = m_width / m_height;
	m_hasExplicitOrthoRect = false;
	auto scale = [zoom](double extent) {
		return extent > zoom ? (2.0f / static_cast<float>(extent)) * static_cast<float>(zoom)
		                     : 2.0f;
	};
	m_canvasScale = Vector2f(scale(width), scale(height));
}

void SceneCamera::SetOrthographicViewRect(double left, double right, double bottom, double top) {
	if (m_perspective) {
		LOG_ERROR("cannot set orthographic view rect on perspective camera");
		return;
	}
	if (!(right > left) || !(top > bottom)) {
		LOG_ERROR("invalid orthographic view rect left=%f right=%f bottom=%f top=%f",
		          left, right, bottom, top);
		return;
	}
	m_orthoLeft = left;
	m_orthoRight = right;
	m_orthoBottom = bottom;
	m_orthoTop = top;
	m_width = right - left;
	m_height = top - bottom;
	m_aspect = m_height > 0.0 ? m_width / m_height : 1.0;
	m_hasExplicitOrthoRect = true;
	m_canvasScale.setZero();
	Update();
}

void SceneCamera::Update() {
	CalculateViewProjectionMatrix();
}


void SceneCamera::AttatchNode(std::shared_ptr<SceneNode> node, const Vector3d& canvas_center) {
	if(!node) {
		LOG_ERROR("Attach a null node to camera");		
		return;
	}
	m_node = node;
	m_nodeCanvasCenter = canvas_center;
	Update();
}

void SceneCamera::SetExplicitView(const Eigen::Vector3d& eye,
                                  const Eigen::Vector3d& center,
                                  const Eigen::Vector3d& up,
                                  const Eigen::Vector3d& destination_offset) {
	m_explicitEye = eye;
	m_explicitCenter = center;
	m_explicitUp = up;
	m_explicitViewOffset = destination_offset;
	m_hasExplicitView = true;
	Update();
}
