import gradio as gr

from config.settings import Settings
from config.task_registry import TaskRegistry
from core.hub_client import HubClient
from core.cache_manager import CacheManager
from core.model_manager import ModelManager
from ui.hub_browser_tab import create_hub_browser_tab
from ui.text_generation_tab import create_text_generation_tab
from ui.chat_tab import create_chat_tab
from ui.agent_tools_tab import create_agent_tools_tab
from ui.api_info_tab import create_api_info_tab
from ui.image_generation_tab import create_image_generation_tab
from ui.video_generation_tab import create_video_generation_tab
from ui.face_swap_tab import create_face_swap_tab
from ui.classification_tab import create_classification_tab
from ui.speech_tab import create_speech_tab
from ui.voice_swap_tab import create_voice_swap_tab
from ui.orpheus_tts_tab import create_orpheus_tts_tab
from ui.object_detection_tab import create_object_detection_tab
from ui.general_runner_tab import create_general_runner_tab
from ui.settings_tab import create_settings_tab
from ui.download_queue_tab import create_download_queue_tab
from ui.agent_orchestrator_tab import create_agent_orchestrator_tab
from ui.ollama_tab import create_ollama_tabs
from ui.components import build_compatible_dropdown_choices
from utils.shutdown import from_this_pc, shutdown_all


def build_app() -> tuple:
    registry = TaskRegistry()
    hub_client = HubClient()
    cache_manager = CacheManager()
    model_manager = ModelManager(registry)

    with gr.Blocks(title=Settings.APP_TITLE) as app:
        with gr.Row(equal_height=True):
            with gr.Column(scale=8):
                gr.Markdown(f"# {Settings.APP_TITLE}")
                gr.Markdown(
                    "Browse, download, and run AI models from Hugging Face Hub locally."
                )
            shutdown_btn = gr.Button("⏻ Shut down", variant="stop", scale=1, min_width=140)
        shutdown_ok = gr.Checkbox(visible=False)
        shutdown_msg = gr.HTML()

        def on_shutdown(confirmed, request: gr.Request):
            if not confirmed:
                return gr.update()
            if not from_this_pc(request):
                return "<p style='color:#c00'>Shut down only works from this PC (http://127.0.0.1:{}/).</p>".format(Settings.SERVER_PORT)
            lines = shutdown_all(model_manager)
            items = "".join(f"<li>{line}</li>" for line in lines)
            return (
                "<div style='padding:12px;border:2px solid #c00;border-radius:8px'>"
                f"<h2>Shut down</h2><ul>{items}</ul>"
                "<p>You can close this tab. Start again from the <b>AI Agent Loader</b> launcher.</p></div>"
            )

        shutdown_btn.click(
            on_shutdown, inputs=[shutdown_ok], outputs=[shutdown_msg],
            js="""() => confirm("Shut down everything?\\n\\n• Unload the model loaded in this app\\n"
                + "• Unload Ollama's models and stop the Ollama service (frees GPU memory)\\n"
                + "• Close the AI Agent Loader web server\\n\\nStart again from the AI Agent Loader launcher.")""",
        )

        download_queue_state = gr.State([])

        create_hub_browser_tab(hub_client, cache_manager, model_manager, download_queue_state)
        create_download_queue_tab(download_queue_state, cache_manager, hub_client)
        dropdowns = create_text_generation_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_chat_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_agent_tools_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_image_generation_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_video_generation_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_face_swap_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_classification_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_speech_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_voice_swap_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_orpheus_tts_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_object_detection_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_general_runner_tab(model_manager, cache_manager, hub_client)
        dropdowns += create_agent_orchestrator_tab(model_manager, cache_manager, hub_client)
        create_ollama_tabs()
        create_settings_tab(model_manager, cache_manager)
        create_api_info_tab(model_manager)

        # Populate all model dropdowns when the page first loads
        def refresh_all_dropdowns():
            cached = cache_manager.get_cached_model_ids()
            allowed_groups = [
                {"text-generation", "text2text-generation", "image-text-to-text", "video-text-to-text", "audio-text-to-text", "document-question-answering", "visual-question-answering"},
                {"text-generation", "text2text-generation", "image-text-to-text", "video-text-to-text", "audio-text-to-text", "document-question-answering", "visual-question-answering"},
                {"text-generation", "text2text-generation", "image-text-to-text", "video-text-to-text", "audio-text-to-text", "document-question-answering", "visual-question-answering"},
                {"text-to-image"},
                {"text-to-video"},
                {"face-swap", "head-swap", "body-swap"},
                {"text-classification"},
                {"image-classification"},
                {"token-classification", "named-entity-recognition"},
                {"automatic-speech-recognition"},
                {"text-to-speech"},
                {"instant-voice-cloning"},
                {"orpheus"},
                {"object-detection"},
                {"summarization"},
                {"translation"},
                {"text-generation", "text2text-generation", "image-text-to-text", "video-text-to-text", "audio-text-to-text", "document-question-answering", "visual-question-answering"},
                set(["text-generation", "summarization", "translation", "text-classification", "image-classification", "token-classification", "automatic-speech-recognition", "text-to-speech", "object-detection", "text-to-image", "text-to-video"]),
                set(["text-generation", "summarization", "translation", "text-classification", "image-classification", "token-classification", "automatic-speech-recognition", "text-to-speech", "object-detection", "text-to-image", "text-to-video"]),
                set(["text-generation", "summarization", "translation", "text-classification", "image-classification", "token-classification", "automatic-speech-recognition", "text-to-speech", "object-detection", "text-to-image", "text-to-video"]),
            ]
            return [
                gr.update(choices=build_compatible_dropdown_choices(cached, allowed_group, cache_manager))
                for allowed_group in allowed_groups
            ]

        app.load(fn=refresh_all_dropdowns, outputs=dropdowns)

    return app, model_manager, cache_manager
