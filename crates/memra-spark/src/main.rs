//! Thin binary entrypoint for the `memra-spark` hardware package.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    memra_spark::serve_main()
}
