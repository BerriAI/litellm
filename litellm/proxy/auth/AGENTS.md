# Auth

- Keep `AIToolTagResolver` as a separate module; never delete or inline it. Its opt-out path must stay zero-cost: check loaded team metadata before touching headers or any cache or datastore.
