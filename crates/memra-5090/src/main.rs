//! Thin binary entrypoint for the `memra-5090` hardware package.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    memra_5090::serve_main()
}
