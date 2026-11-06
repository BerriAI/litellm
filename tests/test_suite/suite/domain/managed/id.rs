use litellm_domain::managed::ManagedId;
use ulid::Ulid;

#[test]
fn managed_ids_from_production_generator_are_random_and_carry_no_provider_info() {
    let a = ManagedId::generate("file", Ulid::new()).unwrap();
    let b = ManagedId::generate("file", Ulid::new()).unwrap();
    assert_ne!(a, b);
    assert_eq!(a.prefix(), "file");
    let (head, tail) = a.as_str().split_once("-lgw_").unwrap();
    assert_eq!(head, "file");
    assert_eq!(tail.len(), 26);
    assert_eq!(ManagedId::parse(a.as_str()).unwrap(), a);
}

#[test]
fn only_the_canonical_spelling_of_an_id_parses() {
    let ulid = Ulid::new();
    let id = ManagedId::generate("vs", ulid).unwrap();
    let lowered = id.as_str().to_lowercase();
    assert!(ManagedId::parse(&lowered).is_err(), "{lowered}");
    for forged in [
        "",
        "file-lgw_",
        "file-lgw_not-a-ulid",
        "-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV",
        "FILE-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV",
        "file_01ARZ3NDEKTSV4RRFFQ69G5FAV",
        "file-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAVX",
        "file-abc123",
    ] {
        assert!(ManagedId::parse(forged).is_err(), "{forged}");
    }
    assert!(ManagedId::generate("Bad", ulid).is_err());
    assert!(ManagedId::generate("", ulid).is_err());
}
