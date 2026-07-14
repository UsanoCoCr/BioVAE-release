import gradio as gr
import csv
import os
from datetime import datetime
from typing import List, Dict

# Experiment configuration
class Config:
    prompts: List[Dict] = [
        {
            "id": 1,
            "text": "a man jumps and brings both arms above his head as he spread his legs and then moves them back into the original position.",
            "model_a": "./analyse/vis_final_demo/0_0_acc.gif",
            "model_b": "./analyse/vis_final_demo/0_0_vanilla.gif",
            "gt": "./analyse/vis_final_demo/0_0_gt.gif"
        },
        {
            "id": 2,
            "text": "a man steps forward holding an object to his head with his left hand.",
            "model_a": "./analyse/vis_final_demo/0_8_acc.gif",
            "model_b": "./analyse/vis_final_demo/0_8_vanilla.gif",
            "gt": "./analyse/vis_final_demo/0_8_gt.gif"
        }
    ]
    output_csv = "user_study_results.csv"
    validation_rules = {"min_score": 1, "max_score": 5}

# Result saving handler
class ResultSaver:
    def __init__(self):
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(Config.output_csv):
            with open(Config.output_csv, "w") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "PromptID",
                    "Q1_ModelA", "Q1_ModelB", "Q1_GT",
                    "Q2_Rank_ModelA", "Q2_Rank_ModelB", "Q2_Rank_GT",
                    "Q3_Rank_ModelA", "Q3_Rank_ModelB", "Q3_Rank_GT",
                    "Q4_Rank_ModelA", "Q4_Rank_ModelB", "Q4_Rank_GT"
                ])

    def save(self, prompt_id, answers):
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(Config.output_csv, "a") as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, prompt_id,
                    *answers["q1_scores"],
                    *answers["q2_ranks"],
                    *answers["q3_ranks"],
                    *answers["q4_ranks"]
                ])
            return True, "Submission successful!"
        except Exception as e:
            return False, f"Error: {str(e)}"

# UI component factory
class ComponentFactory:
    @staticmethod
    def create_video_row():
        with gr.Group():
            gr.Markdown("### Motion Sequences")
            with gr.Row() as row:
                model_a = gr.Image(label="Model A", interactive=False, format="gif")
                model_b = gr.Image(label="Model B", interactive=False, format="gif")
                ground_truth = gr.Image(label="Model C", interactive=False, format="gif")
        return model_a, model_b, ground_truth

    @staticmethod
    def create_question_1():
        with gr.Group():
            gr.Markdown("### 1. Rate Generation Quality (1-5)")
            with gr.Row():
                model_a = gr.Slider(1, 5, step=1, label="Model A")
                model_b = gr.Slider(1, 5, step=1, label="Model B")
                ground_truth = gr.Slider(1, 5, step=1, label="Model C")
        return model_a, model_b, ground_truth

    @staticmethod
    def create_ranking_question(label: str):
        with gr.Group():
            gr.Markdown(f"### {label}")
            with gr.Row():
                model_a = gr.Dropdown(["1", "2", "3"], label="Model A",
                                    info="1=Best, 3=Worst")
                model_b = gr.Dropdown(["1", "2", "3"], label="Model B")
                ground_truth = gr.Dropdown(["1", "2", "3"], label="Model C")
        return model_a, model_b, ground_truth

# Core logic
def get_prompt_by_id(prompt_id: int) -> Dict:
    return next(p for p in Config.prompts if p["id"] == prompt_id)

def validate_ranking(ranks: List[str]) -> bool:
    return len(set(ranks)) == 3 and all(r in ["1", "2", "3"] for r in ranks)

def handle_submission(prompt_selector, q1_a, q1_b, q1_gt, q2_a, q2_b, q2_gt, q3_a, q3_b, q3_gt, q4_a, q4_b, q4_gt):
    prompt_id = prompt_selector
    q1_scores = [q1_a, q1_b, q1_gt]
    q2_ranks = [q2_a, q2_b, q2_gt]
    q3_ranks = [q3_a, q3_b, q3_gt]
    q4_ranks = [q4_a, q4_b, q4_gt]

    if not all(Config.validation_rules["min_score"] <= s <= Config.validation_rules["max_score"]
               for s in q1_scores):
        return False, "Invalid scores detected!"

    if not all(validate_ranking(r) for r in [q2_ranks, q3_ranks, q4_ranks]):
        return False, "Invalid ranking configuration!"

    answers = {
        "q1_scores": q1_scores,
        "q2_ranks": q2_ranks,
        "q3_ranks": q3_ranks,
        "q4_ranks": q4_ranks
    }

    saver = ResultSaver()
    success, msg = saver.save(prompt_id, answers)
    return success, msg

# Build the interface
with gr.Blocks(title="Motion Generation Evaluation", theme=gr.themes.Soft()) as demo:
    saver = ResultSaver()

    gr.Markdown("# Motion Generation User Study\n**Please evaluate the following motion sequences**")

    current_index = gr.State(0)  # Tracks the index of the current question

    with gr.Column(visible=True) as media_container:
        gr.Markdown("### Motion Sequences")
        with gr.Row():
            model_a_img = gr.Image(label="Model A", format="gif", show_label=True)
            model_b_img = gr.Image(label="Model B", format="gif", show_label=True)
            gt_img = gr.Image(label="Ground Truth", format="gif", show_label=True)

    with gr.Column(visible=True) as question_col:
        q1_a, q1_b, q1_gt = ComponentFactory.create_question_1()
        q2_a, q2_b, q2_gt = ComponentFactory.create_ranking_question("2. Generation Quality Ranking")
        q3_a, q3_b, q3_gt = ComponentFactory.create_ranking_question("3. Physical Plausibility Ranking")
        q4_a, q4_b, q4_gt = ComponentFactory.create_ranking_question("4. Text Alignment Ranking")

        submit_btn = gr.Button("Submit Evaluation", variant="primary")
        next_btn = gr.Button("Next", variant="secondary")
        result_output = gr.Textbox(label="Submission Status", interactive=False)

    def update_interface(index):
        if index >= len(Config.prompts):
            return [
                gr.update(visible=False),  # media_container
                None, None, None,          # model_a_img, model_b_img, gt_img
                gr.update(visible=False),  # question_col
                *[gr.update(value=None) for _ in range(12)],  # all question components
                gr.update(visible=False),  # submit_btn
                gr.update(visible=False),  # next_btn
                gr.update(value="All questions completed!")  # result_output
            ]

        prompt = Config.prompts[index]
        print(f"Loading paths:\nA: {prompt['model_a']}\nB: {prompt['model_b']}\nGT: {prompt['gt']}")

        return [
            gr.update(visible=True),   # media_container
            prompt["model_a"],         # model_a_img
            prompt["model_b"],         # model_b_img
            prompt["gt"],              # gt_img
            gr.update(visible=True),   # question_col
            # reset all question components below
            *[None]*12,  # q1_a, q1_b, q1_gt, q2_a,...q4_gt
            gr.update(visible=True),  # submit_btn
            gr.update(visible=True),  # next_btn
            gr.update(value="")  # result_output
        ]

    def next_question(current_index):
        current_index += 1
        return current_index, *update_interface(current_index)

    next_btn.click(
        next_question,
        inputs=current_index,
        outputs=[
            current_index,
            media_container,  # 0
            model_a_img,      # 1
            model_b_img,      # 2
            gt_img,           # 3
            question_col,     # 4
            q1_a, q1_b, q1_gt,  # 5-7
            q2_a, q2_b, q2_gt,  # 8-10
            q3_a, q3_b, q3_gt,  # 11-13
            q4_a, q4_b, q4_gt,  # 14-16
            submit_btn,       # 17
            next_btn,         # 18
            result_output     # 19
        ]
    )

    submit_btn.click(
        handle_submission,
        inputs=[
                current_index,
                q1_a, q1_b, q1_gt,
                q2_a, q2_b, q2_gt,
                q3_a, q3_b, q3_gt,
                q4_a, q4_b, q4_gt
            ],
            outputs=result_output
    )

    # Initialize the interface
    demo.load(
        update_interface,
        inputs=current_index,
        outputs=[
            media_container,  # 0
            model_a_img,      # 1
            model_b_img,      # 2
            gt_img,           # 3
            question_col,     # 4
            q1_a, q1_b, q1_gt,  # 5-7
            q2_a, q2_b, q2_gt,  # 8-10
            q3_a, q3_b, q3_gt,  # 11-13
            q4_a, q4_b, q4_gt,  # 14-16
            submit_btn,       # 17
            next_btn,         # 18
            result_output     # 19
        ]
    )

if __name__ == "__main__":
    demo.launch(share=True)
