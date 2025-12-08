FROM public.ecr.aws/lambda/python:3.12

# Copy requirements.txt
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# Install the specified packages
RUN pip install -r requirements.txt

# Copy function code
COPY lambda_handler.py ${LAMBDA_TASK_ROOT}

# Copy src directory (required for imports)
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Copy data directory (required for profile.json)
COPY data/ ${LAMBDA_TASK_ROOT}/data/

# Set the CMD to your handler
CMD [ "lambda_handler.lambda_handler" ]