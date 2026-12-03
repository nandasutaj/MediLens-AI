# MediLens AI: Major Project Report
**Author:** Nandasuta Jagota  
**Domain:** Artificial Intelligence Internship (SkillFlow Learning)

## Project Overview
MediLens AI is an end-to-end diagnostic dashboard built with Streamlit. It integrates tabular machine learning, deep learning (computer vision), and natural language processing (NLP) to assist in medical evaluations. 

## 1. Cardiovascular Disease Risk (Random Forest)
* **Implementation:** Evaluates patient vitals (age and resting blood pressure). 
* **Logic:** The dashboard uses standard clinical risk thresholds to flag high-probability cardiovascular anomalies (e.g., elevated trestbps > 130).

## 2. Pneumonia Detection (MobileNetV2)
* **Architecture:** MobileNetV2 base model trained on the PneumoniaMNIST dataset for 5 epochs.
* **Performance:** Reached a baseline accuracy of ~80.77%.
* **Challenge & Resolution (Threshold Tuning):** During testing on high-resolution clinical X-rays, the model exhibited class bias and high sensitivity (domain shift), resulting in cautious false-positive diagnoses on healthy lungs (e.g., 84% false-positive confidence). 
* **Mitigation:** I successfully mitigated this by applying **Decision Threshold Tuning**. I adjusted the classification cutoff to a strict **0.90 (90%) confidence threshold** to optimize the ROC operating point, forcing the model to demand high certainty before predicting Pneumonia.

## 3. Patient-Friendly Summary (NLP)
* **Architecture:** DistilBART (`sshleifer/distilbart-cnn-12-6`) via HuggingFace.
* **Implementation:** Loaded directly using `AutoTokenizer` and `AutoModelForSeq2SeqLM` (bypassing deprecated pipeline bugs) to generate plain-English summaries of the technical diagnostic notes for patient readability.

## Conclusion
The project successfully demonstrates a fully functional, locally hosted AI pipeline capable of real-time clinical inference and text generation.
