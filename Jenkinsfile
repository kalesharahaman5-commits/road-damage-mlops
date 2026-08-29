// ============================================================
// Jenkinsfile — Cats vs Dogs MLOps CI/CD Pipeline
// Runs on: Jenkins with Docker + kubectl installed on agent
//
// Required Jenkins credentials:
//   DOCKERHUB_CREDS  — username/password for Docker Hub (or GHCR)
//   KUBECONFIG_CREDS — secret file containing kubeconfig (for k8s deploy)
//
// Required Jenkins plugins:
//   Pipeline, Git, Docker Pipeline, Credentials Binding
// ============================================================

pipeline {
    agent any

    environment {
        IMAGE_NAME    = "your-dockerhub-user/road-damage-classifier"
        IMAGE_TAG     = "${env.GIT_COMMIT?.take(7) ?: 'latest'}"
        FULL_IMAGE    = "${IMAGE_NAME}:${IMAGE_TAG}"
        LATEST_IMAGE  = "${IMAGE_NAME}:latest"
        MODEL_PATH    = "artifacts/model.pt"
    }

    options {
        timeout(time: 60, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '10'))
        timestamps()
    }

    triggers {
        // Poll SCM every 5 minutes as fallback if webhooks aren't configured
        pollSCM('H/5 * * * *')
    }

    stages {

        // ── Stage 1: Checkout ────────────────────────────────────────────────
        stage('Checkout') {
            steps {
                checkout scm
                sh 'git log --oneline -5'
                echo "Branch: ${env.BRANCH_NAME ?: 'unknown'} | Commit: ${env.GIT_COMMIT?.take(7)}"
            }
        }

        // ── Stage 2: Install dependencies & run tests (M3) ─────────────────
        stage('Test') {
            steps {
                sh '''
                    python3 -m pip install --upgrade pip --quiet
                    pip install torch torchvision \
                        --index-url https://download.pytorch.org/whl/cpu --quiet
                    pip install -r requirements.txt -r requirements-dev.txt --quiet
                    python3 -m pytest tests/ -v --tb=short \
                        --cov=src --cov-report=xml:coverage.xml \
                        --junitxml=test-results.xml
                '''
            }
            post {
                always {
                    junit 'test-results.xml'
                    // Publish coverage if Cobertura plugin is installed
                    // cobertura coberturaReportFile: 'coverage.xml'
                }
                failure {
                    echo '❌ Tests failed — aborting pipeline'
                }
            }
        }

        // ── Stage 3: Build Docker image (M2 + M3) ───────────────────────────
        stage('Docker Build') {
            steps {
                sh '''
                    mkdir -p artifacts
                    docker build -t ${FULL_IMAGE} -t ${LATEST_IMAGE} .
                    echo "Built: ${FULL_IMAGE}"
                '''
            }
        }

        // ── Stage 4: Push to registry (M3 — artifact publishing) ────────────
        stage('Push Image') {
            when {
                branch 'main'
            }
            steps {
                withCredentials([usernamePassword(
                        credentialsId: 'DOCKERHUB_CREDS',
                        usernameVariable: 'DOCKER_USER',
                        passwordVariable: 'DOCKER_PASS')]) {
                    sh '''
                        echo "${DOCKER_PASS}" | docker login -u "${DOCKER_USER}" --password-stdin
                        docker push ${FULL_IMAGE}
                        docker push ${LATEST_IMAGE}
                        echo "Pushed: ${FULL_IMAGE}"
                    '''
                }
            }
        }

        // ── Stage 5: Deploy + smoke test (M4) ──────────────────────────────
        stage('Deploy & Smoke Test') {
            when {
                branch 'main'
            }
            steps {
                // Option A: Docker Compose deploy (simpler, no k8s needed)
                sh '''
                    export IMAGE_TAG=${IMAGE_TAG}
                    docker compose pull
                    docker compose up -d
                    echo "Waiting for service to be healthy..."
                    for i in $(seq 1 30); do
                        curl -sf http://localhost:8000/health && break || sleep 2
                    done
                '''

                // Smoke test — health
                sh '''
                    HEALTH=$(curl -sf http://localhost:8000/health)
                    echo "Health: $HEALTH"
                    echo $HEALTH | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d['status']=='ok' else 1)"
                '''

                // Smoke test — prediction
                sh '''
                    python3 -c "from PIL import Image; Image.new('RGB',(224,224),(50,50,200)).save('/tmp/smoke.jpg')"
                    PRED=$(curl -sf -X POST -F "file=@/tmp/smoke.jpg" http://localhost:8000/predict)
                    echo "Prediction: $PRED"
                    echo $PRED | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if 'class' in d else 1)"
                    echo "✅ Smoke tests passed"
                '''
            }
            post {
                failure {
                    sh 'docker compose down || true'
                    error '❌ Smoke tests failed — rolling back'
                }
                success {
                    echo '✅ Deployment successful'
                }
            }
        }

        // ── Optional Stage 6: Kubernetes deploy (M4 alternative) ────────────
        // Uncomment this stage if you have a k8s cluster (kind/minikube/microk8s)
        /*
        stage('K8s Deploy') {
            when { branch 'main' }
            steps {
                withCredentials([file(credentialsId: 'KUBECONFIG_CREDS', variable: 'KUBECONFIG')]) {
                    sh '''
                        kubectl set image deployment/road-damage-classifier \
                            api=${FULL_IMAGE} --record
                        kubectl rollout status deployment/road-damage-classifier --timeout=120s
                    '''
                }
            }
        }
        */
    }

    post {
        always {
            sh 'docker compose down || true'
            cleanWs()
        }
        success {
            echo "✅ Pipeline ${currentBuild.displayName} succeeded — ${FULL_IMAGE}"
        }
        failure {
            echo "❌ Pipeline ${currentBuild.displayName} failed"
        }
    }
}
