fn main() {
    pyo3_build_config::add_libpython_rpath_link_args();
    if pyo3_build_config::get()
        .python_framework_prefix()
        .is_some_and(|p| !p.is_empty())
    {
        pyo3_build_config::add_python_framework_link_args();
    }
}
