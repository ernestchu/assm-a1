import os
from tensorboard.backend.event_processing import event_accumulator
import argparse
import matplotlib.pyplot as plt


arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("--log_dir", type=str, required=True, help="Path to TensorBoard log directory")
arg_parser.add_argument("--max_steps", type=int, default=23)
args = arg_parser.parse_args()
log_dir = args.log_dir

# find the first event file in the directory
event_files = [f for f in os.listdir(log_dir) if f.startswith("events.out")]
if not event_files:
    raise FileNotFoundError("No TensorBoard event files found in directory.")

event_path = os.path.join(log_dir, event_files[0])

# load event file
ea = event_accumulator.EventAccumulator(event_path)
ea.Reload()

# scalars you want to extract
tags = ["Train/Average_Accuracy", "Val/Accuracy"]

data = {}
for tag in tags:
    if tag in ea.Tags()["scalars"]:
        events = ea.Scalars(tag)
        data[tag] = [(e.step, e.value) for e in events][:args.max_steps]
    else:
        print(f"Tag '{tag}' not found in log.")

train_steps, train_acc = zip(*data["Train/Average_Accuracy"])
val_steps, val_acc = zip(*data["Val/Accuracy"])

plt.figure(figsize=(8, 6))
plt.plot(train_steps, train_acc, label="Train Accuracy", linewidth=2)
plt.plot(val_steps, val_acc, label="Validation Accuracy", linewidth=2)

plt.xlabel("Steps")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    'q4-' +
    ('lora' if 'lora' in log_dir.lower() else 'head') + 
    "-acc-plot.pdf"
)

