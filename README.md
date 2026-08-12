# BreastDetect Backend

FastAPI backend for the MammoAnnotate Pro mammography annotation platform —
MongoDB Atlas storage, AWS S3 image storage, JWT auth, and a TensorFlow
U-Net segmentation model.

Deployed on Google Cloud Run via a GitHub-connected Cloud Build trigger.

## Required environment variables / secrets

Set these in the Cloud Run service configuration (never commit them):

- `MONGODB_URI` — `mongodb+srv://<user>:<password>@cluster0.fu6rmsb.mongodb.net/mammogram_db?retryWrites=true&w=majority`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `S3_BUCKET_NAME`

## API

Interactive docs at `/docs` once deployed.
