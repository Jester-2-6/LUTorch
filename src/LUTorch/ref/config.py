"""Historical absolute tolerance used by the original layer comparison tests.

``0.75`` is loose relative to outputs of small dot products on ``[-1, 1]``.
It is not an accuracy claim. The benchmark in ``benchmarks/agreement.py``
reports the errors that were actually measured.
"""

TOLERANCE = 0.75
