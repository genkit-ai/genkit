# menuQA flow

## Build it

```
pnpm build
```

or if you need to, build everything:

```
cd </path/to/genkit>; pnpm run setup; cd -
```

where `</path/to/genkit>` is the top level of the genkit repo.

## Index the menu

This adds `docs/GenkitGrubPub.pdf` to your index (run it first; `menuQA`
fails while the index is empty):

```
genkit flow:run indexMenu
```

or index another pdf:

```
genkit flow:run indexMenu '"./path/to/your/file.pdf"'
```

## Run the flow via cli

```
genkit flow:run menuQA '"What burgers are on the menu?"'
```

## Run the flow in the Developer UI

```
genkit start
```

Click on the `menuQA` flow in the lefthand navigation panel to run the new flow.
