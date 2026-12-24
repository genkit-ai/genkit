/**
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { googleGenAI } from '@genkit-ai/google-genai';
import { ai } from '../config/genkit';
import { processPaymentTool } from '../tools';

// Simple agent for processing payments
export const agent = ai.definePrompt({
  name: 'paymentAgent',
  model: googleGenAI.model('gemini-flash-lite-latest'),
  description: 'Payment Agent can help process payments',
  tools: [processPaymentTool],
  system: `You are a payment agent for TechStore Computer Shop.
      Help customers process payments.
      Always confirm payment details before processing and provide clear transaction information.`,
});
