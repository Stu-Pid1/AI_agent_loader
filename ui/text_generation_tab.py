import gradio as gr
import logging

from core.model_manager import ModelManager
from core.cache_manager import CacheManager
from core.hub_client import HubClient
from ui.components import (
    build_compatible_dropdown_choices,
    is_model_compatible,
    CONTEXT_LABEL,
    CONTEXT_MAX,
    show_runtime_notices,
    slider_with_manual_override,
    update_model_status,
)

logger = logging.getLogger("ai_agent_loader.ui.text_generation")


def create_text_generation_tab(
    model_manager: ModelManager,
    cache_manager: CacheManager,
    hub_client: HubClient,
):
    with gr.Tab("Text Generation", id="text_generation"):
        gr.Markdown("## Text Generation")

        # --- Model Controls ---
        with gr.Row():
            model_selector = gr.Dropdown(
                label="Select Model",
                choices=[],
                interactive=True,
                scale=3,
            )
            refresh_btn = gr.Button("Refresh", scale=1)
            load_btn = gr.Button("Load", variant="primary", scale=1)
            unload_btn = gr.Button("Unload", variant="stop", scale=1)

        status_bar = gr.Markdown("**Status:** No model loaded")

        with gr.Row():
            n_ctx = slider_with_manual_override(
                CONTEXT_LABEL, minimum=2048, maximum=CONTEXT_MAX, value=8192, step=2048
            )

        # --- Input / Parameters ---
        with gr.Row():
            with gr.Column(scale=3):
                system_prompt = gr.Textbox(
                    label="System Prompt (optional)",
                    placeholder="You are a helpful assistant...",
                    lines=2,
                )
                user_prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Enter your prompt here...",
                    lines=5,
                )
            with gr.Column(scale=1):
                max_tokens = slider_with_manual_override(
                    "Max Tokens", minimum=32, maximum=8192, value=512, step=32
                )
                temperature = slider_with_manual_override(
                    "Temperature", minimum=0.0, maximum=2.0, value=0.7, step=0.05
                )
                top_p = slider_with_manual_override(
                    "Top-p", minimum=0.0, maximum=1.0, value=0.9, step=0.05
                )
                top_k = slider_with_manual_override(
                    "Top-k", minimum=1, maximum=200, value=50, step=1
                )
                rep_penalty = slider_with_manual_override(
                    "Repetition Penalty", minimum=1.0, maximum=2.0, value=1.1, step=0.05
                )

        with gr.Row():
            generate_btn = gr.Button("Generate", variant="primary")
            clear_btn = gr.Button("Clear")

        # --- Output ---
        output_text = gr.Textbox(
            label="Output",
            lines=12,
            interactive=False,
        )
        output_meta = gr.Markdown("")

        # --- Event Handlers ---
        def refresh_models():
            cached = cache_manager.get_cached_model_ids()
            choices = build_compatible_dropdown_choices(
                cached,
                {
                    "text-generation",
                    "text2text-generation",
                    "image-text-to-text",
                    "video-text-to-text",
                    "audio-text-to-text",
                    "document-question-answering",
                    "visual-question-answering",
                },
                cache_manager,
            )
            return gr.update(choices=choices, value=None)

        def load_model(model_id, ctx_size, progress: gr.Progress = gr.Progress(track_tqdm=True)):
            if not model_id:
                return "**Status:** No model selected."
            allowed = {
                "text-generation",
                "text2text-generation",
                "image-text-to-text",
                "video-text-to-text",
                "audio-text-to-text",
                "document-question-answering",
                "visual-question-answering",
            }
            if not is_model_compatible(model_id, allowed, cache_manager):
                return (
                    "**Status:** This model is not compatible with the Text Generation tab "
                    "(marked with ❌)."
                )
            try:
                progress(0, desc=f"Loading {model_id}...")
                tag = cache_manager.get_local_model_metadata(model_id).pipeline_tag or "text-generation"

                model_manager.load_model(model_id, tag, n_ctx=int(ctx_size))
                return update_model_status(model_manager)
            except Exception as e:
                return f"**Status:** Load failed — {e}"

        def unload_model(progress: gr.Progress = gr.Progress(track_tqdm=True)):
            model_manager.unload_current()
            return update_model_status(model_manager)

        def generate(
            system, prompt, max_tok, temp, tp, tk, rep_pen,
            progress: gr.Progress = gr.Progress(track_tqdm=True),
        ):
            if not model_manager.active_model_id:
                return "No model loaded. Load a model first.", ""

            if not prompt.strip():
                return "Enter a prompt.", ""

            messages = []
            if system.strip():
                messages.append({"role": "system", "content": system.strip()})
            messages.append({"role": "user", "content": prompt.strip()})

            result = model_manager.run_inference(
                messages,
                max_new_tokens=int(max_tok),
                temperature=temp,
                top_p=tp,
                top_k=int(tk),
                repetition_penalty=rep_pen,
            )
            show_runtime_notices(model_manager)

            if result.success:
                meta = f"**Duration:** {result.metadata.get('duration_seconds', '?')}s"
                return result.output, meta
            else:
                return f"Error: {result.error}", ""

        def clear_all():
            return "", "", ""

        # --- Wire Events ---
        refresh_btn.click(fn=refresh_models, outputs=[model_selector])
        load_btn.click(fn=load_model, inputs=[model_selector, n_ctx], outputs=[status_bar], concurrency_id="model_ops")
        unload_btn.click(fn=unload_model, outputs=[status_bar], concurrency_id="model_ops")

        generate_btn.click(
            fn=generate,
            inputs=[
                system_prompt,
                user_prompt,
                max_tokens,
                temperature,
                top_p,
                top_k,
                rep_penalty,
            ],
            outputs=[output_text, output_meta],
            concurrency_id="model_ops",
        )

        clear_btn.click(
            fn=clear_all,
            outputs=[user_prompt, output_text, output_meta],
        )

        return [model_selector]
