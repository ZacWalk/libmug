// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The words for each of result.h's errors.

#include "libmug/result.h"

namespace libmug
{
	const char* describe(const error e) noexcept
	{
		switch (e)
		{
		case error::none: return "No error.";
		case error::invalid_view:
			return "The view holds no picture libmug reads: an unknown format, a size of zero, a stride shorter than a "
				   "row, or a missing plane.";
		case error::invalid_argument: return "The call was given a size or a plane it cannot take.";
		case error::degenerate:
			return "The geometry has no answer: the landmarks coincide, or the map collapses the plane.";
		case error::outside: return "Too much of the face's crop lies past the picture's edge.";
		case error::not_finite: return "The network gave nothing finite.";
		case error::damaged_model: return "The weights compiled into this build could not be read.";
		}

		return "An unknown error.";
	}
}
