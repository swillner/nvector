# nvector

`nvector` is a small header-only C++ library for working with fixed-dimension
vectors and views over flat storage.

It is useful when data is stored as one contiguous vector, but the code that
uses it wants multi-dimensional indexing, iteration positions, or cheap views
with different dimensions.

## Use

Include the umbrella header:

```cpp
#include "nvector.h"
```

Create a vector by giving an initial value and one size per dimension:

```cpp
nvector::Vector<double, 2> matrix(0.0, 3, 4);

matrix(1, 2) = 5.0;        // unchecked access
double x = matrix.at(1, 2); // checked access
```

The storage is still flat and can be accessed when needed:

```cpp
std::vector<double>& data = matrix.data();
```

## Iteration

Views and vectors can be iterated directly:

```cpp
for (double& value : matrix) {
    value = 1.0;
}
```

`foreach_element` passes the position first, followed by the element:

```cpp
matrix.foreach_element([](std::size_t row, std::size_t col, double& value) {
    value = static_cast<double>(row + col);
    return true; // return false to stop early
});
```

## Slices

Explicit slices use `{begin, size, stride}`:

```cpp
nvector::Vector<double, 2> view_like(
    0.0,
    nvector::Slice{0, 3, 4},
    nvector::Slice{0, 4, 1}
);
```

`begin` must be non-negative and `stride` must be positive. Invalid slice
definitions throw `std::invalid_argument` when a view or vector is initialized
from them.

## Splitting Views

`split` can turn selected dimensions into an inner view. A `true` entry becomes
part of the inner view, and a `false` entry stays in the outer view:

```cpp
auto rows = matrix.split<nvector::Split<false, true>>();
auto row = rows(1);
row(2) = 7.0;
```

## Multiple Views

Use `collect` with the free `foreach_*` helpers to operate on several compatible
views:

```cpp
nvector::Vector<double, 2> a(0.0, 3, 4);
nvector::Vector<double, 2> b(1.0, 3, 4);

nvector::foreach_view(nvector::collect(a, b),
    [](std::size_t row, std::size_t col, double& x, double& y) {
        x = y + static_cast<double>(row + col);
        return true;
    });
```

## OpenMP / Parallelization

The `foreach_parallel`, `foreach_view_parallel`, and
`foreach_aligned_parallel` helpers use OpenMP when the translation unit is
compiled with OpenMP enabled, for example with `-fopenmp` on GCC or Clang.

Without OpenMP enabled, the same functions compile and run as ordinary serial
loops.
