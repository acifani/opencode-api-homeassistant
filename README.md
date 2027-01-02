# OpenCode API

OpenCode API lets Home Assistant use the models in your [OpenCode](https://opencode.ai/docs/console/api/) account. For each OpenCode API profile, it adds:

- **Conversation agents** you can pick in Assist for chat or voice. With Home Assistant tools enabled, they control the devices you expose.
- **AI Task entities** for automations and scripts. Through `ai_task.generate_data`, `ai_task.evaluate`, and `ai_task.generate_image`, they generate text, structured data, answers to typed questions, or images.
- On an OpenCode Go plan, **sensors** for your 5-hour, weekly, and monthly usage and when each resets, plus a binary sensor that turns on when you hit a limit.

It is a community integration, not an official OpenCode or Home Assistant product.

<!-- ha-marketplace:exclude-start -->
## Install

[![Open your Home Assistant instance and open this repository in the Marketplace.](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=acifani&repository=opencode-api-homeassistant&category=integration)

1. Select the badge above, or go to **Settings** > **Marketplace** > **Add from link**, enter `https://github.com/acifani/opencode-api-homeassistant`, and add it.
2. Open its Marketplace page and select **Install**.
3. Go to **Settings** > **Devices & services** > **Add integration** and select **OpenCode API**, or select this badge:

   [![Open your Home Assistant instance and start setting up OpenCode API.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=opencode_api)

To install manually instead, copy `custom_components/opencode_api` into the `custom_components` folder in your Home Assistant configuration folder, then continue from step 3.
<!-- ha-marketplace:exclude-end -->

## Features

Add a subentry for each agent or task you want to use.

| Subentry | Use | Plans |
| --- | --- | --- |
| Conversation | Assist chat or a voice pipeline with speech services | Pay as you go, Go with acknowledgment |
| Text task | Generate text or structured data | Pay as you go, Go with acknowledgment |
| Decision task | Answer typed questions | Pay as you go, Go |
| Image task | Generate images | Pay as you go only |
| Speech-to-text | Transcribe speech in a voice pipeline | Pay as you go only |

## Requirements

You need:

- Home Assistant 2026.12.0 or later.
- An [OpenCode Console](https://opencode.ai/console) API key with **Models** › **Request** permission, which also covers listing models.
- Internet access from Home Assistant to `https://opencode.ai`.

## Configure a profile

A profile is one config entry with one API key and one plan. Add the integration more than once to use several keys, workspaces, or plans.

1. Go to **Settings** > **Devices & services** > **Add integration** > **OpenCode API**.
2. Enter a **Profile name**.
3. Paste the **API key**.
4. Select the **Plan**, **Pay as you go** or **OpenCode Go**.
5. On Go, decision tasks work without the acknowledgment. To enable chat and text tasks, select **Go coding-use acknowledgment**. OpenCode built Go for coding agents, so read the [OpenCode Go client rules](https://opencode.ai/docs/console/go/#where-can-i-use-it) first.

To change the profile, open its menu under **Settings** > **Devices & services** and select **Reconfigure**. Leave the API key blank to keep the current key. You can't change the plan there. Add a new profile for another plan.

### Add a subentry

1. Open the profile and select **Add entry**.
2. Choose conversation, text task, decision task, image task, or speech-to-text.
3. Enter a name.
4. Choose a model from the list for that type.
5. For a conversation, select one or more **Home Assistant tools** to let the agent query or control Home Assistant.
6. To guide a conversation agent or text task, add optional **Instructions**. Conversation instructions support Home Assistant templates; text task instructions are plain text.
7. For conversations and text tasks, **Model settings** appears if the model supports it. Leave **Reasoning effort** on **Auto** and **Temperature** blank to use the provider's defaults. GPT models accept a temperature only with effort set to **None**.

The model list shows only models that support the profile's plan and the subentry type. Tools and attachment types also depend on the model.

## Use

- **Assist.** Under **Settings** > **Voice assistants**, edit an assistant and choose your OpenCode conversation agent. To let the agent control devices, enable Home Assistant tools on the subentry and expose the relevant entities under **Voice assistants** > **Expose**.
- **Speech-to-text.** Your voice assistant's language guides transcription when it has a two-letter code. Use **Context** for names or terms the model should spell correctly.
- **AI Tasks.** In an automation, script, or **Settings** > **Tools** > **Actions**, select `ai_task.generate_data`, `ai_task.evaluate`, or `ai_task.generate_image`. Select the corresponding OpenCode AI Task entity. Image tasks accept reference images only with Grok Imagine and Nano Banana.

The integration sends prompts, supported attachments, and enabled tool results to OpenCode. On Go, it also sends the Home Assistant conversation ID for routing. If you supply a custom ID, don't put sensitive information in it. See [model privacy and retention](https://opencode.ai/docs/console/go/#privacy).

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Invalid API key | Create a current key in the Console and reconfigure the profile. |
| Permission error | Give the key **Models** › **Request** permission. |
| Plan does not cover this request | Check that the key's workspace has the selected plan. |
| Budget or credits exhausted | Add credit or raise the budget in the Console. |
| Rate limit reached | Wait and retry. On Go, you can also enable Extra Usage in the Console. |
| OpenCode is unavailable | Check your connection and the [OpenCode status page](https://status.opencode.ai/), then try again. |
| No models in the list | Check the key access, plan, and subentry type. |
| An AI Task model is missing or incompatible | Reconfigure the subentry and select a compatible model. Keep the existing subentry so automations can keep targeting its entity. |
| Model capability details are unavailable | Try again later, or reconfigure the subentry with another model. |
| Unsupported attachment | Use up to four files totaling 20 MiB or less per request, of types the model lists. Decision tasks accept images only. |

## Remove

1. Delete the profile under **Settings** > **Devices & services**.
2. Uninstall from the Marketplace. For a local install, delete `custom_components/opencode_api` and restart Home Assistant.
3. Revoke the API key in the Console if no other client uses it.

## License

The integration code is [MIT-licensed](LICENSE). See the [OpenCode brand guidelines](https://opencode.ai/brand) for the artwork; it is not MIT-licensed. OpenCode and its logo are trademarks of Anomaly.
