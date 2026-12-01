use std::env;

use litellm_db_testing::{Error, migrate};

#[tokio::main]
async fn main() -> Result<(), Error> {
    let url = env::var("DATABASE_URL").map_err(Error::DatabaseUrl)?;
    let applied = migrate(&url).await?;
    println!("applied {applied} migrations");
    Ok(())
}
