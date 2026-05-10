find_package(OpenMP REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -O3")

pybind11_add_module(core_rbgs solver.cc equ.cc grid.cc)
target_link_libraries(core_rbgs PRIVATE OpenMP::OpenMP_CXX)
