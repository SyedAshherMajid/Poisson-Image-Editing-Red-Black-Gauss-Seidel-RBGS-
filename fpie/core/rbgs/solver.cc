#include "solver.h"

PYBIND11_MODULE(core_rbgs, m) {
  py::class_<RBGSEquSolver>(m, "EquSolver")
      .def(py::init<int>())
      .def("partition", &RBGSEquSolver::partition)
      .def("reset",     &RBGSEquSolver::reset)
      .def("sync",      &RBGSEquSolver::sync)
      .def("step",      &RBGSEquSolver::step);

  py::class_<RBGSGridSolver>(m, "GridSolver")
      .def(py::init<int, int, int>())
      .def("reset",     &RBGSGridSolver::reset)
      .def("sync",      &RBGSGridSolver::sync)
      .def("step",      &RBGSGridSolver::step);
}
