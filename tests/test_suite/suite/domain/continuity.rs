use litellm_domain::continuity::*;
use litellm_domain::ids::{CredentialId, TeamId};
use litellm_domain::router::ContinuityDomain;
use ulid::Ulid;

fn provenance(domain: ContinuityDomain) -> Provenance {
    Provenance {
        domain,
        team: TeamId::new(Ulid::new()),
        issued_at_ms: 1_762_000_000_123,
    }
}

#[test]
fn plain_roundtrip() {
    for domain in [
        ContinuityDomain::Credential(CredentialId::new(Ulid::new())),
        ContinuityDomain::ProviderFamily("anthropic".to_owned()),
        ContinuityDomain::ProviderFamily(String::new()),
    ] {
        let p = provenance(domain);
        assert_eq!(decode_plain(&encode_plain(&p)), Ok(p));
    }
}

#[test]
fn plain_roundtrip_keeps_extreme_timestamps() {
    for issued_at_ms in [0, u64::MAX] {
        let p = Provenance {
            issued_at_ms,
            ..provenance(ContinuityDomain::ProviderFamily("openai".to_owned()))
        };
        assert_eq!(decode_plain(&encode_plain(&p)), Ok(p));
    }
}

#[test]
fn decode_rejects_malformed_input() {
    let cred = encode_plain(&provenance(ContinuityDomain::Credential(
        CredentialId::new(Ulid::new()),
    )));

    assert_eq!(decode_plain(&[]), Err(ProvenanceError::Truncated));
    for len in 0..cred.len() {
        assert_eq!(
            decode_plain(&cred[..len]),
            Err(ProvenanceError::Truncated),
            "len {len}"
        );
    }

    let mut wrong_version = cred.clone();
    wrong_version[0] = 9;
    assert_eq!(
        decode_plain(&wrong_version),
        Err(ProvenanceError::UnknownVersion(9))
    );

    let mut unknown_tag = cred.clone();
    unknown_tag[25] = 7;
    assert_eq!(
        decode_plain(&unknown_tag),
        Err(ProvenanceError::UnknownDomain(7))
    );

    let mut trailing = cred.clone();
    trailing.push(0);
    assert_eq!(decode_plain(&trailing), Err(ProvenanceError::TrailingBytes));

    let mut bad_family = encode_plain(&provenance(ContinuityDomain::ProviderFamily(
        "x".to_owned(),
    )));
    bad_family.push(0xff);
    assert_eq!(
        decode_plain(&bad_family),
        Err(ProvenanceError::InvalidFamily)
    );
}
