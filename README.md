# FastAPI Model Deployment on AWS Elastic Beanstalk

## Prerequisites
- AWS account
- AWS CLI installed and configured
- Docker installed locally

## Steps

1. **Build Docker Image Locally (optional)**
   ```zsh
   sudo docker build -t fastapi-app .
   ```

2. **Test Locally (optional)**
   ```zsh
   sudo docker run -p 8000:8000 fastapi-app
   ```
   Visit http://localhost:8000 to verify.

3. **Initialize Elastic Beanstalk App**
   ```zsh
   eb init -p docker fastapi-app --region <your-aws-region>
   eb create fastapi-env
   eb open
   ```

4. **Update and Redeploy**
   ```zsh
   eb deploy
   ```

## Notes
- Ensure your FastAPI app is named `app` in `app.py` (i.e., `app = FastAPI()`)
- All dependencies are in `requirements.txt`
- For custom domains, SSL, scaling, see AWS docs

## Useful Links
- [Elastic Beanstalk Docker Docs](https://docs.aws.amazon.com/elasticbeanstalk/latest/dg/create_deploy_docker.html)
- [FastAPI Deployment](https://fastapi.tiangolo.com/deployment/)
