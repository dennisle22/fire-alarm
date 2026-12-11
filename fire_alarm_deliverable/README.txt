Fire and Smoke Detection - assessment deliverable

  general_report.pdf
      Main report: data, model choice, measurement method, results,
      limitations and improvement plan.

  demo_weekcases_report.pdf
      Supporting document: demo results per clip, failure cases grouped by
      scenario with annotated examples, and the enhancement plan.

  Fire_Smoke_Detection_Citations.docx
      Datasets, models, libraries and literature, with URLs and access dates.

  AI Usage Log - Retrospective.docx
      AI usage diary and retrospective.

  measurement_scripts.md
      Which script produces which result, the command to reproduce each table,
      and the exact definition of the ground truth, IoU and confidence
      thresholds. The scripts themselves live in the repository.

  demo_video/
      Seven clips run end to end through the alarm system (RF-DETR Nano,
      confidence 0.40, alarm after 3 consecutive frames, sampled at 2 fps).
      Boxes are detections; the top banner shows the alarm state.
      alerts.jsonl records every alarm with timestamp, class, confidence and box.

Full code and weights: https://github.com/dennisle22/fire-alarm
