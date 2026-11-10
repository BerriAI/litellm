//! `ContainersProvider` on the OpenAI wire: containers and their files.

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::provider::{
    Call, ContainersProvider, Created, DeleteOutcome, DeploymentView, ProviderFuture,
    ProviderResourceRef, ResolvedCredentials, Upload,
};
use litellm_protocol::containers;

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec, created};

const CONTAINERS: &str = "containers";
const FILES: &str = "files";
const FILE_FIELD: &str = "file";

impl ContainersProvider for OpenAiFamilies {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, containers::CreateRequest>,
    ) -> ProviderFuture<'a, Created<containers::Container>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let container: containers::Container = self
                .json(&ctx, Spec::post(&[CONTAINERS]).json(&call.request)?)
                .await?;
            Ok(created(&container.id.clone(), container))
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::Container> {
        Box::pin(async move {
            self.json(
                &Ctx::bare(d, c),
                Spec::get(&[CONTAINERS, container.expose()]),
            )
            .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(&Ctx::bare(d, c), &[CONTAINERS, container.expose()])
                .await
        })
    }

    fn create_file_on<'a>(
        &'a self,
        container: &'a ProviderResourceRef,
        call: Call<'a, Upload<containers::CreateFileRequest>>,
    ) -> ProviderFuture<'a, Created<containers::ContainerFile>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { fields, files } = call.request;
            let parts = read_parts(files, &[FILE_FIELD], MAX_UPLOAD_BYTES).await?;
            if parts.len() > 1 || (parts.is_empty() && fields.file_id.is_none()) {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            let spec = self.multipart(&[CONTAINERS, container.expose(), FILES], &fields, &parts)?;
            let file: containers::ContainerFile = self.json(&ctx, spec).await?;
            Ok(created(&file.id.clone(), file))
        })
    }

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::ContainerFile> {
        Box::pin(async move {
            let spec = Spec::get(&[CONTAINERS, container.expose(), FILES, file.expose()]);
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(
                &Ctx::bare(d, c),
                &[CONTAINERS, container.expose(), FILES, file.expose()],
            )
            .await
        })
    }
}
