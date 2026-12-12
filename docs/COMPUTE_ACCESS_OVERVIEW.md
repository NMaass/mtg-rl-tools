# Compute access

Shared configuration lives in [`config/compute.json`](../config/compute.json).
It contains account selectors, endpoint names, and credential references, never
secret values. Agents should read it before using local or hosted compute.

## Verified on this Mac

- **OpenCode Go / DeepSeek swarm:** the Keychain registry has
  `opencode-go-api-key`. `config/compute.json` records the provider, model ID,
  credential reference, and planned default concurrency. The model pin is
  **DeepSeek V4.1 Flash 1017**. The execution wrapper/coordinator are not part
  of this main-branch setup bundle.
- **Swarm and boards:** `config/compute.json` records the OpenCode Go model
  pin. The repository's canonical task board is `mtg_research_program/task_board.json`;
  readable views are `TASK_BOARD.md` and `BOARD.html`, with discussion/evidence
  in `message_board/`. The coordinator implementation is not included in this
  setup bundle.
- **Google Cloud:** gcloud has configurations `default` and `la-ag`. Per the
  request to use personal Cloud, repo helper commands are pinned to `default`.
  Its saved account is on the `avodah.dev` domain, but it has no project
  configured and has not been confirmed as the requested personal identity.
  The separate `la-ag` profile points at `laag-avodah-dev` and must not be used
  here. Listing projects failed because the saved login needs reauthentication.
  The ADC file exists, but its identity and project were not verified, so do
  not treat it as the personal account's credentials.
- **Kaggle:** the official CLI 2.2.5 is installed in an isolated `uv` tool
  environment. It needed the missing `six` dependency added to that tool
  environment. The `~/.kaggle` directory exists, but no OAuth token, API token,
  or legacy `kaggle.json` was present at the earlier inventory. Since then,
  Nick completed CLI OAuth login; a read-only one-row `kaggle kernels list`
  query succeeded. Current account accelerator quota has not been checked.
- **Tailscale workstation:** Tailscale is running on this Mac. The Windows peer
  recorded in ignored `.compute.local.json` is online and answered a ping via
  DERP. SSH on port 22 refused the connection, so remote shell, GPU inventory,
  and workstation logs are not available yet. Repo-local experiment logs are under
  `mtg_research_program/outputs/`; OpenCode shard logs are under
  `mtg_research_program/swarm/`.
- **Google notebooks / Cloud Run:** “Google Workbook” could mean Colab or
  Vertex AI Workbench; neither was verified. No Cloud Run service or other
  cloud resource is configured. The config keeps cloud resource creation off.

## Agent entry points

```sh
# Explicitly select the non-LAAG gcloud profile for read-only discovery
scripts/personal-gcloud.sh projects list

# After the personal Google login is refreshed and a project is verified:
scripts/personal-gcloud.sh config set project PROJECT_ID
scripts/personal-gcloud.sh compute instances list

# Kaggle CLI; OAuth is already authenticated:
kaggle kernels list
```

For Google, use gcloud's no-launch-browser flow so the authorization link can
be opened in the intended Chrome profile. For Kaggle, OAuth login is complete;
use the CLI normally. Do not put Kaggle or Google credentials in this repo.

Use only confirmed subscription access or verified credits. Do not create Cloud
Run services, VMs, notebooks, or other billable resources without a recorded
budget. Keep Kaggle and Google credentials in their normal local credential
stores, and never commit reusable API keys or long-lived tokens. Keep source
game logs and raw datasets private; copy only approved reports and artifacts
between machines.

## Remaining setup

1. Refresh the `default` Google profile. It has one saved active account, but
   API token refresh fails. Use the command and steps below to sign into the
   intended personal Google identity.
2. Confirm whether “Google Workbook” means Colab or Vertex AI Workbench, and
   whether the intended Google account is the saved `avodah.dev` identity or a
   different personal account.
3. Enable or identify a supported remote access service on the Windows
   workstation, then verify it before recording GPU/log paths. Tailscale
   connectivity alone does not provide remote shell access.
4. Check the current Kaggle accelerator quota in that authenticated account.

Do not paste reusable API keys or long-lived tokens into chat, this repository,
or a command line.

## Refreshing personal Google Cloud CLI access

The helper pins all commands to the non-LAAG `default` configuration. Run:

```sh
scripts/personal-gcloud.sh auth login --no-launch-browser
```

Open the authorization URL it prints in the Chrome profile for the intended
personal Google identity, finish Google's sign-in/consent, and paste the
one-time code back into the waiting terminal. Then list projects and select an
existing personal project:

```sh
scripts/personal-gcloud.sh projects list
scripts/personal-gcloud.sh config set project PROJECT_ID
scripts/personal-gcloud.sh config get-value project
```

If local Python/Google client libraries need Application Default Credentials,
that is a separate credential store. First verify which identity is currently
in `~/.config/gcloud/application_default_credentials.json`; if it is not the
intended personal account, refresh it with
`gcloud auth application-default login --no-launch-browser` using the same
browser/code flow. Do not assume the existing ADC file belongs to `default`.

To inspect promotional Google Cloud credits, open the Billing **Credits** page
for the personal billing account and check remaining balance, status, scope,
and expiration. Cloud Billing credits are different from Colab compute units.
Do not create a Workbench instance, Cloud Run service, or other billable
resource just to test login.

## Enabling SSH on the Windows workstation

The Windows Tailscale peer is reachable, but port 22 currently refuses
connections. Tailscale SSH's server mode doesn't support Windows, so this setup
uses Microsoft OpenSSH Server carried over the tailnet.

On the workstation, open **PowerShell as Administrator** and run:

```powershell
Get-WindowsCapability -Online | Where-Object Name -like 'OpenSSH.Server*'
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic

$MacTailscaleIPv4 = Read-Host 'Mac Tailscale IPv4 (run tailscale ip -4 on the Mac)'
# Restrict the built-in SSH firewall rule to this Mac's current Tailscale IP.
Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' |
  Get-NetFirewallAddressFilter |
  Set-NetFirewallAddressFilter -RemoteAddress $MacTailscaleIPv4
```

The Tailscale IP is device-stable unless an admin changes the assignment or
the device is removed/reset. If that happens, update the firewall filter. The
workstation's private MagicDNS name is in ignored `.compute.local.json`. After
the service starts, test from the Mac with
`ssh WINDOWS_USERNAME@WORKSTATION_TAILSCALE_DNS`. The first connection will ask
you to verify the Windows host-key fingerprint. Microsoft's setup guide
confirms the optional feature, `sshd` service, and firewall rule steps.
