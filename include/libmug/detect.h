// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Finding faces - YuNet, the network libfacedetection trains, run on libmug's own kernels over a picture's
// luminance - as boxes, five landmarks and a confidence each, in the upright space the picture is shown in, in an
// order that does not depend on the network's scores; and the similarity that aligns a face's landmarks on the
// template recognition crops faces to, which a build without recognition keeps.
//
// Threads: a detector holds the buffers its calls reuse, so it serves one thread at a time; give each thread its
// own. Detectors on different threads run at once: they share YuNet's weights, read once - safely, whichever thread
// detects first - and never changed after. What detect() answers is the caller's: it points into nothing of the
// detector's or the view's.

#pragma once

#include "libmug/image.h"
#include "libmug/result.h"

#include <array>
#include <memory>
#include <vector>

namespace libmug
{
	constexpr int landmark_count = 5;

	// The centres of the eye on the picture's left and the eye on its right, the tip of the nose, then the mouth's
	// corners, left and right.
	using landmarks = std::array<point, landmark_count>;

	// One face, upright: its box - which reaches past the picture's edge where the face does - its landmarks, and
	// how sure the network is that it is a face, from 0 to 100.
	struct face
	{
		rect bounds;
		landmarks marks{};
		int confidence = 0;
	};

	// The faces in one picture.
	struct face_set
	{
		// The upright size of the picture the faces are measured in: the view's, turned as it is shown.
		extent shown;
		// Left to right, then top to bottom, then larger first: order_faces' order.
		std::vector<face> faces;
	};

	struct detect_options
	{
		// The least confidence, from 0 to 100, a face is reported with.
		int confidence = 70;
		// The long edge of the luminance the network reads; a larger picture is reduced to it first, and 0 or less
		// reads it whole. The network's time is in proportion to the plane's pixels, and the smallest face it finds
		// grows as the plane shrinks.
		int edge = 640;
		// The narrowest and shortest face reported, as a fraction of the picture's short edge.
		double min_face_edge = 0.03;
	};

	// The detector. Made in any thread; a detector moved from is as one newly made.
	class face_detector
	{
	public:
		face_detector();
		~face_detector();

		face_detector(const face_detector&) = delete;
		face_detector& operator=(const face_detector&) = delete;
		face_detector(face_detector&&) noexcept;
		face_detector& operator=(face_detector&&) noexcept;

		// The faces in a picture, of a box overlapping another's by more than 45% of their union only the more
		// confident; none found is a face_set with no faces. Fails with invalid_view for a view that is not valid(),
		// and damaged_model for a build whose compiled-in network cannot be read.
		result<face_set> detect(const image_view& image, const detect_options& options = {});

		struct state;

	private:
		std::unique_ptr<state> _state;
	};

	// The stable order: left to right, then top to bottom, then larger first, compared in whole pixels, so a picture
	// read again at another size lists the same faces the same way. The network's own order follows its scores.
	void order_faces(std::vector<face>& faces);

	// The side of the square crop SFace reads, in whose pixels its template places the five landmarks.
	constexpr int crop_extent = 112;

	// The similarity - rotation, one scale and translation - fitted by least squares to carry five upright landmarks
	// onto the template SFace was trained with, in its 112-pixel crop, as FaceRecognizerSF fits it: a frame in which
	// every face's eyes, nose and mouth sit in about the same place. Fails with degenerate for landmarks that all
	// coincide.
	result<affine> template_fit(const landmarks& marks);
}
