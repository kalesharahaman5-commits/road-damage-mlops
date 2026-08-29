# Jenkins Setup Guide — Cats vs Dogs MLOps

## 1. Install Jenkins (Windows — simplest)

```powershell
# Option A: winget
winget install Jenkins.Jenkins

# Option B: download the .msi installer
# https://www.jenkins.io/download/  →  Windows → .msi
```

After install, Jenkins starts on http://localhost:8080

---

## 2. First-time Jenkins setup

1. Open http://localhost:8080
2. Get the unlock password:
   - Windows: `type C:\ProgramData\Jenkins\.jenkins\secrets\initialAdminPassword`
3. Choose **"Install suggested plugins"**
4. Create your admin user
5. Jenkins is ready

---

## 3. Install extra plugins

Go to **Manage Jenkins → Plugins → Available plugins** and install:

| Plugin | Purpose |
|---|---|
| **Pipeline** | Declarative Jenkinsfile support |
| **Git** | Clone your GitHub repo |
| **Docker Pipeline** | `docker.build()` steps |
| **Credentials Binding** | Secret injection into pipeline |
| **Blue Ocean** (optional) | Better pipeline UI |

---

## 4. Add credentials

Go to **Manage Jenkins → Credentials → Global → Add Credentials**:

| ID | Type | Value |
|---|---|---|
| `DOCKERHUB_CREDS` | Username/password | Your Docker Hub login |
| `KUBECONFIG_CREDS` | Secret file | Your kubeconfig (only for k8s deploy) |

---

## 5. Create the Pipeline job

1. **New Item** → name it `cats-dogs-mlops` → select **Pipeline** → OK
2. Under **Pipeline**:
   - Definition: `Pipeline script from SCM`
   - SCM: Git
   - Repository URL: `https://github.com/YOUR_USERNAME/cats-dogs-mlops`
   - Branch: `*/main`
   - Script Path: `Jenkinsfile`
3. **Save**

---

## 6. Trigger a build

- Click **Build Now** on the job page, OR
- Push a commit to the `main` branch (if webhooks are configured)

---

## 7. View pipeline stages

Click the build number → **Console Output** or install **Blue Ocean** for a visual pipeline view.

---

## 8. Connect Jenkins to GitHub (webhook — optional but recommended)

1. In GitHub repo → **Settings → Webhooks → Add webhook**
2. Payload URL: `http://YOUR_JENKINS_IP:8080/github-webhook/`
3. Content type: `application/json`
4. Events: **Just the push event**

Now every `git push` to `main` triggers the pipeline automatically.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `docker: command not found` in Jenkins | Add Docker's bin to Jenkins PATH, or install Docker Desktop |
| `python3: command not found` | Install Python, add to system PATH |
| `Permission denied` on Docker socket | Add Jenkins service user to `docker` group |
| Port 8080 already in use | Change Jenkins port in `jenkins.xml` → `--httpPort=8090` |
