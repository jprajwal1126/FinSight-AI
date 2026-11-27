import { CommonModule } from '@angular/common';
import { Component } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { RouterOutlet } from '@angular/router';
import { NgbDropdownModule } from '@ng-bootstrap/ng-bootstrap';
import { Observable, map } from 'rxjs';
import { APP_CONSTANTS } from '../constants/app.constants';
import { DBService } from '../services/db.service';
import { UtilsService } from '../services/utils.service';
import { ChatService } from '../services/chatgpt.service';
import OpenAI from 'openai';

export const LLM_MODES = {
  recommendation: "Recommendation System",
  qa: "Question Answering",
  rawLLM: "Raw LLM"
};

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, RouterOutlet, FormsModule, NgbDropdownModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss'
})
export class AppComponent {
  public title: string = "FinSight.ai";
  public streamText: string = "";
  public promptText: string = "";
  public llmModes: any = LLM_MODES;
  public selectedMode: string = LLM_MODES.recommendation;
  public sourceDocs: any[] = [];
  public sampleQueries: string[] = [
    "LSTM vs Transformer models for stock price prediction",
    "Impact of financial news sentiment on market volatility",
    "Reinforcement learning strategies for algorithmic trading"
  ];

  public isPristine: boolean = true;
  public isFetchingDocs: boolean = false;
  public isLoading: boolean = false;
  public hasError: boolean = false;
  public hasQAResult: boolean = false;
  public copied: boolean = false;
  public errorMessage: string = "";

  constructor(private db: DBService, private utils: UtilsService, private chat: ChatService) {}

  private openai = new OpenAI({
    apiKey: APP_CONSTANTS.openAIKey,
    dangerouslyAllowBrowser: true
  });

  get isInTranstion(): boolean {
    return this.isFetchingDocs || this.isLoading;
  }

  get hasResult(): boolean {
    return !this.isInTranstion && !this.isPristine && !this.hasError;
  }

  get isInQAMode(): boolean {
    return this.hasQAResult;
  }

  selectSampleQuery(query: string): void {
    this.promptText = query;
    this.getAnswer();
  }

  copyResponse(): void {
    if (!this.streamText || !navigator?.clipboard) {
      return;
    }
    navigator.clipboard.writeText(this.streamText).then(() => {
      this.copied = true;
      setTimeout(() => {
        this.copied = false;
      }, 2000);
    });
  }

  getAnswer(): void {
    const trimmedPrompt = this.promptText.trim();
    if (!trimmedPrompt) {
      this.isPristine = false;
      this.hasError = true;
      this.errorMessage = "Please enter a research question before submitting.";
      return;
    }

    this.streamText = "";
    this.isPristine = false;
    this.hasError = false;
    this.hasQAResult = false;
    this.copied = false;

    if (this.selectedMode == LLM_MODES.rawLLM) {
      const prepared_prompt = this.getPromptForLLM(trimmedPrompt);
      this.isLoading = true;
      this.openai.chat.completions.create({
        model: "gpt-3.5-turbo-0125",
        messages: [{ role: 'user', content: prepared_prompt }],
        max_tokens: 200
      }).then((result) => {
        this.streamText = result.choices[0].message.content || '';
        this.isLoading = false;
      }).catch((error) => {
        console.error("Error processing GPT result", error);
        this.isLoading = false;
        this.hasError = true;
        this.errorMessage = "Error in processing GPT result. Verify your OpenAI API key.";
      });
    } else {
      this.isFetchingDocs = true;
      const request = this.selectedMode == LLM_MODES.recommendation ? this.getRecommendation() : this.getQAResponse();
      request.pipe(
        map((data) => {
          this.isFetchingDocs = false;
          if (data.context && data.context.doc_count > 0) {
            this.sourceDocs = data.context.documents.map((doc: any) => doc.metadata);
          } else if (data.documentList) {
            this.sourceDocs = data.documentList;
          }
          return data.prompt;
        })
      ).subscribe({
        next: (prepared_prompt: string) => {
          this.isLoading = true;
          this.openai.chat.completions.create({
            model: "gpt-3.5-turbo-0125",
            messages: [{ role: 'user', content: prepared_prompt }],
            max_tokens: this.selectedMode == LLM_MODES.recommendation ? 800 : 200
          }).then((result) => {
            this.streamText = result.choices[0].message.content || '';
            this.isLoading = false;
          }).catch((error) => {
            console.error("Error processing GPT result", error);
            this.isLoading = false;
            this.hasError = true;
            this.errorMessage = "Error in processing GPT result. Verify your OpenAI API key.";
          });
        },
        error: (err) => {
          console.error("Error from DB call", err);
          this.isFetchingDocs = false;
          this.hasError = true;
          this.errorMessage = "Error in fetching documents from backend.";
        }
      });
    }
  }

  private getQAResponse(): Observable<any> {
    this.hasQAResult = true;
    return this.db.getQAPrompt(this.promptText.trim());
  }

  private getRecommendation(): Observable<any> {
    this.hasQAResult = true;
    return this.db.getRecommendationPrompt(this.promptText.trim());
  }

  public changeMode(mode: any): void {
    if (mode && this.llmModes[mode]) {
      this.selectedMode = this.llmModes[mode];
    }
  }

  public getPromptForLLM(prompt: string): string {
    const completedQuestion = " Return a concise response in less than 200 words.";
    return prompt + completedQuestion;
  }
}
