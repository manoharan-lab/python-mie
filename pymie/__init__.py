# Copyright 2016-2026, Vinothan N. Manoharan
#
# This file is part of the pymie Python package.
#
# This package is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This package is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with
# this package. If not, see <https://www.gnu.org/licenses/>.

"""Pure Python library for Mie scattering calculations.

Notes
-----
For the history of this package, see the Notes in `pymie.mie`.
"""

from .quantity import ureg, Quantity, LENGTH_UNIT  # noqa: F401
from .metadata import (Coord, Attr, UNPOLARIZED,  # noqa: F401
                       X_POLARIZED, Y_POLARIZED)
from .xmie import (cross_sections, efficiencies,  # noqa: F401
                   differential_cross_section, scattering_amplitudes,
                   integrated_cross_section)

# structcol's tests use pymie.size_parameter() and pymie.q(); keep these names
# until those tests call mie.x() and mie.q()
from .mie import x as size_parameter, q  # noqa: F401
