use crate::protocol::game_rpc::{perovskite_game_client::PerovskiteGameClient, *};
use std::future::Future;
use tonic::transport::Channel;
use tonic::{Request, Response};

pub type ResponseOr<T> = tonic::Result<Response<T>>;

/// A trait that allows dispatching over an in-process server or a network server.
pub trait PerovskiteGrpcStub: Send + Sync + Clone + 'static {
    fn game_stream<'a>(
        &'a mut self,
        request: impl tonic::codegen::tokio_stream::Stream<Item = StreamToServer>
            + Send
            + Unpin
            + 'static,
    ) -> impl Future<
        Output = anyhow::Result<
            impl tonic::codegen::tokio_stream::Stream<Item = tonic::Result<StreamToClient>>
                + Unpin
                + Send
                + Sync
                + 'static,
        >,
    > + Send
           + 'a;

    fn get_block_defs<'a>(
        &'a mut self,
        request: Request<GetBlockDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetBlockDefsResponse>> + Send + 'a;

    fn get_item_defs(
        &mut self,
        request: Request<GetItemDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetItemDefsResponse>>;

    fn list_media(
        &mut self,
        request: Request<ListMediaRequest>,
    ) -> impl Future<Output = ResponseOr<ListMediaResponse>>;

    fn get_media<'a>(
        &'a mut self,
        request: Request<GetMediaRequest>,
    ) -> impl Future<Output = ResponseOr<GetMediaResponse>> + Send + 'a;

    fn get_entity_defs(
        &mut self,
        request: Request<GetEntityDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetEntityDefsResponse>>;

    fn get_audio_defs(
        &mut self,
        request: Request<GetAudioDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetAudioDefsResponse>>;
}

// A tonic client, which takes &mut self and sends the request over the network
impl PerovskiteGrpcStub for PerovskiteGameClient<Channel> {
    fn game_stream<'a>(
        &'a mut self,
        request: impl tonic::codegen::tokio_stream::Stream<Item = StreamToServer>
            + Send
            + Unpin
            + 'static,
    ) -> impl Future<
        // return a future
        Output = anyhow::Result<
            // that will eventually yield a result
            // whose Ok (successful establishment) would be a stream that then yields messages or errors
            impl tonic::codegen::tokio_stream::Stream<Item = tonic::Result<StreamToClient>>
                + Unpin // and itself does not need to be pinned to be polled
                + Send // and can be sent between threads
                + Sync // and can have references shared between threads
                + 'static, // and can remain live as long as the caller needs
        >,
    > + Send // where the future can go onto a work-stealing executor
           // while the future itself must be driven to completion during `self`'s lifetime.
           + 'a {
        async move {
            let response = self.game_stream(request).await?;
            Ok(response.into_inner())
        }
    }

    fn get_block_defs<'a>(
        &'a mut self,
        request: Request<GetBlockDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetBlockDefsResponse>> + Send + 'a {
        self.get_block_defs(request)
    }

    fn get_item_defs(
        &mut self,
        request: Request<GetItemDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetItemDefsResponse>> {
        self.get_item_defs(request)
    }

    fn list_media(
        &mut self,
        request: Request<ListMediaRequest>,
    ) -> impl Future<Output = ResponseOr<ListMediaResponse>> {
        self.list_media(request)
    }

    fn get_media<'a>(
        &'a mut self,
        request: Request<GetMediaRequest>,
    ) -> impl Future<Output = ResponseOr<GetMediaResponse>> + Send + 'a {
        self.get_media(request)
    }

    fn get_entity_defs(
        &mut self,
        request: Request<GetEntityDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetEntityDefsResponse>> {
        self.get_entity_defs(request)
    }

    fn get_audio_defs(
        &mut self,
        request: Request<GetAudioDefsRequest>,
    ) -> impl Future<Output = ResponseOr<GetAudioDefsResponse>> {
        self.get_audio_defs(request)
    }
}
