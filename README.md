# Masters Thesis - Facial Feature Tracking with Event Cameras

<video src="screenshots/output.mp4" controls width="600"></video>

This project aims to leverage the temporal-spatial density of event cameras in order to track facial features and movements at high speed with potential applications in the animation field.


## Current Pipeline

- Extract key landmarks in facial features
    - Using mediapipe
    - Random initiation
    - Using a short time window $(t, t + \Delta t)$ as an initation phase to group and find areas of the face with large event triggering.
 
- Track these features using ETAP
- Reconstrcut a facial mesh from these features.
