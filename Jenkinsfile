// SmartShop pipeline for Jenkins: same steps as .github/workflows/ci.yml
// Jenkins stops at the first stage that fails.

pipeline {
    agent any

    options {
        skipDefaultCheckout()     // the code is downloaded in our own Checkout stage
        disableConcurrentBuilds() // one build at a time for each branch
    }

    environment {
        IMAGE = 'ghcr.io/mohamedhouij03/smartshop'
    }

    stages {
        stage('Checkout') {
            steps {
                script {
                    // "scm" is the GitHub repository configured in the Jenkins job
                    env.COMMIT = checkout(scm).GIT_COMMIT
                }
            }
        }

        // Python 3.11 comes from the official Docker image, not from the Jenkins server
        stage('Install Dependencies') {
            agent {
                docker {
                    image 'python:3.11-slim'
                    reuseNode true // work in the same folder as the other stages
                }
            }
            steps {
                // The virtual environment keeps the packages for the next stage
                sh '''
                    python -m venv --clear "$WORKSPACE_TMP/venv"
                    . "$WORKSPACE_TMP/venv/bin/activate"
                    python -m pip install --only-binary=:all: --require-hashes -r requirements.lock.txt
                '''
            }
        }

        stage('Automated Tests') {
            agent {
                docker {
                    image 'python:3.11-slim'
                    reuseNode true
                }
            }
            steps {
                sh '''
                    . "$WORKSPACE_TMP/venv/bin/activate"
                    python -m pytest -v
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                sh 'docker build -t "$IMAGE:jenkins-$COMMIT" .'
            }
        }

        stage('Verify the Container') {
            steps {
                // No port is opened on the computer: /health is called from inside the container.
                // The API loads the model when it starts, so this fails if the model is missing.
                sh '''
                    rm -f container.id
                    docker run -d --cidfile container.id "$IMAGE:jenkins-$COMMIT"

                    for attempt in $(seq 1 20); do
                        sleep 3
                        if docker exec "$(cat container.id)" python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/health').read().decode())" 2>/dev/null; then
                            exit 0
                        fi
                    done

                    echo "The API did not answer. Container logs:"
                    docker logs "$(cat container.id)"
                    exit 1
                '''
            }
            post {
                always {
                    // Remove the test container, even if the check failed
                    sh 'docker rm -f "$(cat container.id)"'
                }
            }
        }

        stage('Publish to GHCR') {
            when {
                branch 'develop'
            }
            environment {
                // Jenkins credential with the ID "ghcr": gives GHCR_USR and GHCR_PSW
                GHCR = credentials('ghcr')
            }
            steps {
                sh '''
                    echo "$GHCR_PSW" | docker login ghcr.io -u "$GHCR_USR" --password-stdin
                    docker tag "$IMAGE:jenkins-$COMMIT" "$IMAGE:latest"
                    docker push "$IMAGE:jenkins-$COMMIT"
                    docker push "$IMAGE:latest"
                '''
            }
            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        always {
            // Free the disk space used by the Python packages
            sh 'rm -rf "$WORKSPACE_TMP/venv"'
        }
    }
}
