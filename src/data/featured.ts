// Posts shown under "Start here" on the home page, in this order, with the one-line reason to read each.
export const START_HERE: { slug: string; why: string }[] = [
  { slug: 'dataloader-num-workers-windows', why: 'Why more DataLoader workers made training slower on Windows, and the one argument that fixes it.' },
  { slug: 'torch-compile-on-windows', why: 'What it took to get torch.compile running on Windows and what it bought in training speed.' },
  { slug: 'what-actually-breaks-exporting-pytorch-to-onnx', why: 'The export failures I actually hit going from PyTorch to ONNX, and how each one was fixed.' },
  { slug: 'cpu-vs-gpu-serving-crossover', why: 'At what request rate a GPU starts to beat a CPU for serving a small model.' },
  { slug: 'imu-har-subject-vs-random-split', why: 'How much a random train/test split overstates accuracy on wearable-sensor data.' },
  { slug: 'seed-noise-vs-real-improvements', why: 'How far the random seed alone moves accuracy, which sets the bar for every other comparison here.' },
];
