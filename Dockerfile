
# Use Python 3.11 slim as the base image
FROM python:3.11-slim

# Create a non-root user for Hugging Face Spaces
RUN useradd -m -u 1000 user

# Switch to the non-root user
USER user

# Set the home directory and update the PATH
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH

# Set the working directory
WORKDIR $HOME/app

# Copy the requirements.txt file into the working directory
COPY --chown=user requirements.txt .

# Install all required Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy the remaining project files into the working directory
COPY --chown=user . .

# Create the FAISS database from the PDF during the Docker build
RUN python ingest.py

# Expose port 7860 for the application
EXPOSE 7860

# Start the application using Gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:7860", "--timeout", "180", "--workers", "1", "app:app"]
