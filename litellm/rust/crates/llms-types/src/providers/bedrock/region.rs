use strum::EnumString;

/// Python's `AmazonBedrockGlobalConfig().get_all_regions()`, the list `get_all_bedrock_regions` caches
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumString)]
pub enum BedrockRegion {
    #[strum(serialize = "us-east-1")]
    UsEast1,
    #[strum(serialize = "us-east-2")]
    UsEast2,
    #[strum(serialize = "us-west-1")]
    UsWest1,
    #[strum(serialize = "us-west-2")]
    UsWest2,
    #[strum(serialize = "us-gov-east-1")]
    UsGovEast1,
    #[strum(serialize = "us-gov-west-1")]
    UsGovWest1,
    #[strum(serialize = "eu-west-1")]
    EuWest1,
    #[strum(serialize = "eu-west-2")]
    EuWest2,
    #[strum(serialize = "eu-west-3")]
    EuWest3,
    #[strum(serialize = "eu-central-1")]
    EuCentral1,
    #[strum(serialize = "eu-central-2")]
    EuCentral2,
    #[strum(serialize = "eu-south-1")]
    EuSouth1,
    #[strum(serialize = "eu-south-2")]
    EuSouth2,
    #[strum(serialize = "eu-north-1")]
    EuNorth1,
    #[strum(serialize = "ap-northeast-1")]
    ApNortheast1,
    #[strum(serialize = "ap-northeast-2")]
    ApNortheast2,
    #[strum(serialize = "ap-northeast-3")]
    ApNortheast3,
    #[strum(serialize = "ap-south-1")]
    ApSouth1,
    #[strum(serialize = "ap-south-2")]
    ApSouth2,
    #[strum(serialize = "ap-southeast-1")]
    ApSoutheast1,
    #[strum(serialize = "ap-southeast-2")]
    ApSoutheast2,
    #[strum(serialize = "ca-central-1")]
    CaCentral1,
    #[strum(serialize = "sa-east-1")]
    SaEast1,
}
