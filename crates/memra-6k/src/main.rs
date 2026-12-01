//! Thin binary entrypoint for the `memra-6k` hardware package.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    memra_6k::serve_main()
}
